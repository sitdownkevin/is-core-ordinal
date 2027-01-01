"""Four-bit block quantization for the frozen prior-work encoder."""

import json
from contextlib import ExitStack

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as q

from .prompts import query


@triton.jit
def unpack(w, low, scale, dest, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    code = tl.load(w + pos // 2).to(tl.int32)
    value = (code >> ((pos % 2) * 4)) & 15
    result = tl.load(low + pos // 32).to(tl.float32) + value * tl.load(scale + pos // 32).to(
        tl.float32
    )
    tl.store(dest + pos, result)


class Packed(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.shape = weights.shape
        assert weights.numel() % 1024 == 0
        blocks = weights.view(-1, 32).float()
        low, high = torch.aminmax(blocks, dim=1)
        self.low = low.half()
        self.scale = ((high - low) / 15).clamp_min(1e-7).half()
        indices = (
            ((blocks - self.low[:, None]) / self.scale[:, None])
            .round()
            .clamp_(0, 15)
            .to(torch.uint8)
        )
        self.codes = (indices[:, ::2] | (indices[:, 1::2] << 4)).contiguous()

    def forward(self, x):
        w = x.new_empty(self.shape)
        unpack[(w.numel() // 1024,)](self.codes, self.low, self.scale, w, BLOCK=1024)
        return F.linear(x, w)


class Scorer:
    def __init__(self, path, letters="ABCDEFGHI"):
        conf = AutoConfig.from_pretrained(path, local_files_only=True).text_config
        conf._attn_implementation = "sdpa"
        with torch.device("meta"):
            model = q.Qwen3_5TextModel(conf)
        model.rotary_emb = q.Qwen3_5TextRotaryEmbedding(conf, device="cuda")
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.letters = letters
        _, self.ids = query(self.tok, "Example", letters)
        index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        with ExitStack() as scope:
            files = {
                name: scope.enter_context(safe_open(path / name, framework="pt", device="cpu"))
                for name in sorted(set(index.values()))
            }
            self.head = (
                files[index["lm_head.weight"]].get_tensor("lm_head.weight")[self.ids].to("cuda")
            )
            for key, p in list(model.named_parameters()):
                src = "model.language_model." + key
                w = files[index[src]].get_tensor(src)
                assert p.shape == w.shape
                path, field = key.rsplit(".", 1)
                module = model.get_submodule(path)
                if isinstance(module, nn.Linear) and min(w.shape) >= 512:
                    assert module.bias is None
                    model.set_submodule(path, Packed(w.cuda()))
                else:
                    device = "cpu" if path == "embed_tokens" else "cuda"
                    setattr(module, field, nn.Parameter(w.to(device), requires_grad=False))
        self.model = model.eval()
        self.latent = {}
        for i in (15, 23, 27, 31):
            self.model.layers[i].register_forward_hook(self.capture(i))

    def capture(self, index):
        def hook(module, args, output):
            states = output[0] if isinstance(output, tuple) else output
            self.latent[index] = F.normalize(states[0, -1].float(), dim=0)
            if index == 23:
                self.latent[24] = F.normalize(F.normalize(states[0].float(), dim=1).mean(0), dim=0)

        return hook

    @torch.inference_mode()
    def __call__(self, prompt):
        tokens, codes = query(self.tok, prompt, self.letters)
        assert codes == self.ids
        embeddings = self.model.embed_tokens(torch.tensor([tokens])).to("cuda")
        hidden = self.model(inputs_embeds=embeddings, use_cache=False).last_hidden_state
        return F.linear(hidden[0, -1], self.head).float().cpu().numpy()

    def vectors(self):
        return torch.stack([self.latent[k] for k in sorted(self.latent)]).half().cpu().numpy()
