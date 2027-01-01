"""Pool contextual states over passages at the rubric decision token."""

from contextlib import ExitStack

from .linguistic import DIMS
from .passages import passages
from .prompts import windows

LAYERS = (31, 47, 55, 63)
MEAN_LAYERS = (31, 47)
NAMES = tuple(f"last_{i}" for i in LAYERS) + tuple(f"mean_{i}" for i in MEAN_LAYERS)
INSTRUCTIONS = {
    "te": (
        "Identify the focal theoretical claim. Contrast it with the authors’ description of earlier "
        "theory and empirical results. Rate the change in the theoretical relationship itself. "
        "An established effect tested in another population is level 1. Empirical validation of "
        "an existing proposition for the first time is level 2. A novel contingency or mechanism "
        "on a known link is level 3. A new link or process is level 4. A substantively new construct, "
        "reconceptualization, or new nomology is level 5. Disregard purely methodological innovations."
    ),
    "ta": (
        "Identify the article’s a priori predictions and how the authors justify them. "
        "Induction or speculation alone means level 1. Distinguish references to past empirical "
        "findings from conceptual reasoning and actual use of an existing framework. A model "
        "drawn by the authors is not necessarily an earlier model. Reserve level 5 for a rationale "
        "that explicitly uses an existing theory to explain why the predictions follow."
    ),
}


def capture(model, ids, codes):
    """Retain a few vectors per layer without keeping all token states in memory."""
    import torch
    from torch.nn.functional import normalize

    observed = {}

    def hook(index):
        def save(module, inputs, output):
            states = output[0] if isinstance(output, tuple) else output
            observed[f"last_{index}"] = normalize(states[0, -1].float(), dim=0)
            if index in MEAN_LAYERS:
                pooled = normalize(states[0].float(), dim=1).mean(0)
                observed[f"mean_{index}"] = normalize(pooled, dim=0)

        return save

    x = torch.tensor([ids], device=model.device)
    with ExitStack() as stack:
        for index in LAYERS:
            handle = model.model.layers[index].register_forward_hook(hook(index))
            stack.callback(handle.remove)
        result = model(
            input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1
        )
    features = torch.stack([observed[name] for name in NAMES])
    return features, result.logits[0, -1, codes].float()


def prompts(text, rubric):
    sections = {d: passages(text, d) for d in DIMS}
    for dim in DIMS:
        schema = dict(
            rubric[dim], instructions=rubric[dim]["instructions"] + " " + INSTRUCTIONS[dim]
        )
        yield dim, "\n".join(p["text"] for p in sections[dim]), schema


def encode(model, tok, text, rubric, codes):
    """Weight each window by its share of the selected passage text."""
    from torch.nn.functional import normalize

    result = {}
    for dim, section, schema in prompts(text, rubric):
        hidden, logits = 0.0, 0.0
        for ids, length in windows(tok, section, schema):
            state, decision = capture(model, ids, codes[dim])
            hidden = hidden + state * (length / len(section))
            logits = logits + decision * (length / len(section))
        vectors = normalize(hidden, dim=1).half().float().cpu().numpy()
        for name, vector in zip(NAMES, vectors, strict=True):
            if dim == "ta" or name.startswith("mean"):
                result[f"{dim}_{name}"] = vector
        if dim == "ta":
            result["passage_logits"] = logits.cpu().numpy()
    return result
