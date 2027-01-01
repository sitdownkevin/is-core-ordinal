"""Versioned numeric arrays and the shared lexical vocabulary for portable inference."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from . import __version__
from .data.dataset import DIMS
from .features.extraction import VERSION

FILES = ("scorer.npz", "config.json", "vocabulary.json")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def pack(model):
    """Serialize only the numerical parameters used by the two ordinal estimators."""
    contents = {}
    for dim in DIMS:
        head = model[dim]
        for key in ("intercept", "means", "deviations", "contrast_coef", "prevalence"):
            if key in head:
                contents[f"{dim}.{key}"] = head[key]
        for key, value in head["coef"].items():
            contents[f"{dim}.coef.{key}"] = value
        for i, value in enumerate(head["calibration"]):
            contents[f"{dim}.calibration.{i}"] = value
    for dim in DIMS:
        for name, (mean, scale) in model[dim]["scales"].items():
            contents[f"{dim}.center.{name}"] = mean
            contents[f"{dim}.scale.{name}"] = scale
    return contents


def unpack(values):
    state = {}
    for key, value in values.items():
        if not np.issubdtype(value.dtype, np.number) or not np.isfinite(value).all():
            raise ValueError(f"Invalid numeric array: {key}")
        node = state
        *parts, name = key.split(".")
        for part in parts:
            node = node.setdefault(part, {})
        node[name] = value.item() if value.ndim == 0 else value
    for dim in DIMS:
        head = state[dim]
        scale = head.pop("scale")
        head["scales"] = {k: (v, scale[k]) for k, v in head.pop("center").items()}
        head["calibration"] = tuple(head["calibration"][str(i)] for i in range(4))
    return state


def save_bundle(path, model, *, training=None):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Choose an empty weights directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        root = Path(folder) / "bundle"
        root.mkdir()
        contents = pack(model)
        words = model["counter"].get_feature_names_out()
        # Retain terms used by at least one of the two lexical feature blocks.
        prevalence = [f"{d}.prevalence" for d in DIMS]
        used = np.logical_or.reduce([contents[k] >= 0.11 for k in prevalence])
        if not used.any():
            raise ValueError("The vocabulary has no terms shared across papers")
        for k in prevalence:
            contents[k] = contents[k][used]
        np.savez_compressed(root / "scorer.npz", **contents)
        write_json(root / "vocabulary.json", {"scorer": words[used].tolist()})
        write_json(root / "config.json", {"feature_version": VERSION})
        write_json(
            root / "manifest.json",
            dict(
                format=2,
                software=__version__,
                sha256={name: checksum(root / name) for name in FILES},
            ),
        )
        if training is not None:
            write_json(root / "training.local.json", training)
        root.replace(path)


def load_bundle(path):
    """Read the scoring parameters shared by the first two checkpoint formats."""
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] not in (1, 2) or any(
        checksum(path / k) != manifest["sha256"][k] for k in FILES
    ):
        raise ValueError("Invalid checkpoint format or checksum")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if config["feature_version"] != VERSION:
        raise ValueError("Invalid model configuration")
    vocab = json.loads((path / "vocabulary.json").read_text(encoding="utf-8"))
    with np.load(path / "scorer.npz", allow_pickle=False) as data:
        state = unpack(data)
    state["counter"] = CountVectorizer(vocabulary=vocab["scorer"])
    return state
