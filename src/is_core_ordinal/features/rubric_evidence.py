"""Estimate rubric distributions and evidence support with a frozen language model."""

import json
from importlib.resources import files

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .hidden_states import encode
from .linguistic import DIMS, SOURCES, analyze, excerpt, hypotheses
from .prompts import build_prompt, query, windows

FOCUS = {
    "te": (
        "Identify the main relationship, then check what was already proposed and what was tested. "
        "Distinguish replication in a new setting from a first test of a previously proposed effect. "
        "A new method or dataset alone provides no evidence of a new theoretical relationship. "
        "Reserve the top level for an original construct or a substantial reconceptualization."
    ),
    "ta": (
        "Inspect how the paper derives predictions before reporting results. "
        "Distinguish citations to prior findings from causal explanations. "
        "Identify whether the model comes from earlier work. For the top level, require an existing "
        "theory and a clear explanation of why its mechanism implies the predictions."
    ),
}
QUESTIONS = {
    "te": {
        "contribution": "Do the authors explicitly claim a theoretical contribution or a new explanation?",
        "replication": "Does the main test replicate an effect that had been demonstrated empirically?",
        "prior_theory": "Had earlier theory already proposed the focal effect before its first empirical test?",
        "mechanism": "Is a new mediator or moderator added to an established relationship?",
        "relation": "Is the central relationship itself new to prior theory and empirical work?",
        "construct": "Is a genuinely new construct, major reconceptualization, or new nomology introduced?",
        "method": "Does the claimed novelty chiefly concern the method, dataset or empirical context?",
    },
    "ta": {
        "induction": "Is the study inductive without predictions specified before analysis?",
        "hypothesis": "Are explicit directional hypotheses or predictions derived before the empirical tests?",
        "findings": "Are predictions supported only by earlier empirical findings?",
        "rationale": "Does a prior conceptual argument explain the predicted direction?",
        "model": "Are predictions derived from a previously published model or diagram?",
        "theory": "Is an existing theory explicitly used to derive focal predictions?",
        "derivation": "Do the authors explain a causal mechanism through which a named existing theory implies their predictions?",
    },
}


def classify(model, tok, prompts):
    """Batch last-token decisions with a bounded padded token budget."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    tasks = sorted(enumerate(prompts), key=lambda item: len(item[1][0]))
    results = [None] * len(tasks)
    start = 0
    while start < len(tasks):
        stop = start + 1
        while stop < len(tasks) and len(tasks[stop][1][0]) * (stop - start + 1) <= 4096:
            stop += 1
        part = tasks[start:stop]
        n = len(part[-1][1][0])
        x = torch.tensor([[pad] * (n - len(ids)) + ids for _, (ids, _) in part], device="cuda")
        mask = torch.tensor(
            [[0] * (n - len(ids)) + [1] * len(ids) for _, (ids, _) in part], device="cuda"
        )
        logits = (
            model(input_ids=x, attention_mask=mask, use_cache=False, logits_to_keep=1)
            .logits[:, -1]
            .float()
        )
        for z, (j, (_, codes)) in zip(logits, part):
            results[j] = z[codes].softmax(0).tolist()
        start = stop
    return results


def evaluate_probes(model, tok, evidence, dim):
    findings = []
    candidates = []
    prompts = []
    for name, question in QUESTIONS[dim].items():
        passages = [r for r in evidence[dim] if name in r["cues"]]
        if not passages:
            findings.append(
                dict(name=name, answer="unknown", quote="", start=None, probs=[0.0, 0.0, 1.0])
            )
            continue
        body = "\n".join(f"Passage {i + 1}: {c['text']}" for i, c in enumerate(passages))
        choices = "A: yes, passage 1. C: no, passage 1. "
        if len(passages) == 2:
            choices += "B: yes, passage 2. D: no, passage 2. "
        choices += "U: unknown. Only choose yes or no when explicitly supported by that passage."
        codes = "ABCDU" if len(passages) == 2 else "ACU"
        prompts.append(query(tok, body + "\n" + question + "\n" + choices, codes))
        candidates.append((name, passages))
    for (name, passages), prob in zip(candidates, classify(model, tok, prompts)):
        n = len(passages)
        summary = [sum(prob[:n]), sum(prob[n:-1]), prob[-1]]
        choice = summary.index(max(summary))
        answer = ("yes", "no", "unknown")[choice]
        span = None
        if choice != 2:
            support = prob[choice * n : (choice + 1) * n]
            span = passages[support.index(max(support))]
        findings.append(
            dict(
                name=name,
                answer=answer,
                start=span["start"] if span else None,
                quote=span["text"] if span else "",
                probs=summary,
            )
        )
    return sorted(findings, key=lambda v: v["name"])


def assess_hypotheses(model, tok, text):
    claims = hypotheses(text)
    prompts = []
    for claim in claims:
        body = (
            f"Argument: {claim['basis']}\nPrediction: {claim['quote']}\n"
            "What is the strongest explicit basis for this specific prediction? "
            "A: speculation alone. B: past empirical findings. C: an existing conceptual argument. "
            "D: a prior published model. E: an existing theory with a rationale linking it to this prediction. "
            "U: insufficient information or not an a priori prediction. A theory name alone is insufficient for E."
        )
        prompts.append(query(tok, body, "ABCDEU"))
    for claim, prob in zip(claims, classify(model, tok, prompts)):
        claim.update(source=SOURCES[prob.index(max(prob))], probs=prob)
    return claims


def rubric_scores(teacher, tok, text, rubric, codes):
    score = torch.zeros(9, device="cuda")
    for ids, count in windows(tok, text, rubric):
        x = torch.tensor([ids], device="cuda")
        logits = teacher(
            input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1
        ).logits[0, -1, codes]
        score += logits.float() * (count / len(text))
    return score.softmax(-1).tolist()


class RubricEncoder:
    def __init__(self, path):
        resource = files("is_core_ordinal.configs") / "rubric.json"
        self.rubric = json.loads(resource.read_text(encoding="utf-8"))
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.codes = {d: build_prompt(self.tok, "test", self.rubric[d])[1] for d in DIMS}
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, device_map="cuda", dtype=torch.bfloat16
        ).eval()

    @torch.inference_mode()
    def __call__(self, text):
        result = encode(self.model, self.tok, text, self.rubric, self.codes)
        evidence = analyze(text)
        result["statistics"] = np.asarray(evidence["stats"])
        for dim in DIMS:
            rubric = self.rubric[dim]
            focused = dict(rubric, instructions=rubric["instructions"] + " " + FOCUS[dim])
            focused_text = text[:4200] + "\n" + excerpt(text, evidence, dim, 6200)
            full = rubric_scores(self.model, self.tok, text, rubric, self.codes[dim])
            direct = rubric_scores(self.model, self.tok, focused_text, focused, self.codes[dim])
            findings = evaluate_probes(self.model, self.tok, evidence, dim)
            values = full + [p for item in findings for p in item["probs"]] + direct
            if dim == "ta":
                claims = assess_hypotheses(self.model, self.tok, text)
                mass = np.zeros(len(SOURCES))
                for claim in claims:
                    mass += claim["probs"]
                values.extend(mass / max(len(claims), 1))
                values.append(np.log1p(len(claims)))
            result[dim + "_rubric"] = np.asarray(values)
        return result
