"""Estimate support for the focal predictions in the reported prior literature."""

import re

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .prior_work import SPLIT, extract


def questions(data):
    abstract = data["abstract"] or data["opening"]
    prior = [x["text"] for x in data["antecedents"]]
    additions = [x["text"] for x in data["difference"]]
    focal = data["hypotheses"][:2]
    if not focal:
        focal = [
            s
            for s in SPLIT.split(abstract)
            if len(s) > 50
            and re.search(
                r"(?i)we find|we show|results|suggest|findings|effect|relationship|predict|evidence",
                s,
            )
        ][:2]
    if not focal:
        focal = additions[:2] or [abstract or data["title"]]
    premise = " ".join(prior[:3]) or data["title"]
    pairs = [
        (premise, re.sub(r"(?i)^(?:hypothesis|proposition|H)\s*\d+[abc]?[\s.:]+", "", s)[:330])
        for s in (focal[0], focal[-1])
    ]

    return pairs


class EntailmentEncoder:
    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True, dtype=torch.float32
        ).eval()
        if self.model.config.label2id != {"entailment": 0, "neutral": 1, "contradiction": 2}:
            raise ValueError("Unexpected entailment label order")

    @torch.inference_mode()
    def __call__(self, text):
        pairs = questions(extract(text))
        tokens = self.tokenizer(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            padding=True,
            truncation="longest_first",
            max_length=512,
            return_tensors="pt",
        )
        return {"entailment": self.model(**tokens).logits.numpy()}
