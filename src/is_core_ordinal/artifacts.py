"""Versioned numeric arrays and ordered vocabularies for portable inference."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from . import __version__
from .data.dataset import DIMS
from .features.extraction import VERSION

FILES = ("scorer.npz", "review.npz", "config.json", "vocabulary.json")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def arrays(head):
    """Serialize numerical coefficients only, excluding document identity and estimator objects."""
    result = {"intercept": head["intercept"]}
    for key in ("means", "deviations", "contrast_coef", "mean", "variance", "prevalence"):
        if key in head:
            result[key] = head[key]
    for key, value in head["coef"].items():
        result["coef." + key] = value
    for i, value in enumerate(head.get("calibration", ())):
        result["calibration." + str(i)] = value
    return result


def pack(state):
    contents = {}
    for dim in DIMS:
        for key, value in arrays(state[dim]).items():
            contents[dim + "." + key] = value
    for prefix, part in [("", state), ("te.", state["te"]), ("ta.", state["ta"])]:
        for name, (mean, scale) in part.get("scales", {}).items():
            contents[prefix + "center." + name] = mean
            contents[prefix + "scale." + name] = scale
    if "prevalence" in state:
        contents["prevalence"] = state["prevalence"]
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
    for part in (state, state["ta"], state["te"]):
        if "center" in part:
            scale = part.pop("scale")
            part["scales"] = {k: (v, scale[k]) for k, v in part.pop("center").items()}
        if "calibration" in part:
            part["calibration"] = tuple(part["calibration"][str(i)] for i in range(4))
    return state


def save_bundle(path, model, screen, threshold, *, training=None):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Choose an empty weights directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        root = Path(folder) / "bundle"
        root.mkdir()
        vocabulary = {}
        for name, state in (("scorer", model), ("review", screen)):
            contents = pack(state)
            words = state["counter"].get_feature_names_out()
            # Only retain terms used by at least one of the two lexical feature blocks.
            prevalence = [k for k in contents if k.endswith("prevalence")]
            used = np.logical_or.reduce([contents[k] >= 0.11 for k in prevalence])
            if not used.any():
                raise ValueError("The vocabulary has no terms shared across papers")
            for k in prevalence:
                contents[k] = contents[k][used]
            vocabulary[name] = words[used].tolist()
            np.savez_compressed(root / (name + ".npz"), **contents)
        write_json(root / "vocabulary.json", vocabulary)
        write_json(root / "config.json", dict(threshold=float(threshold), feature_version=VERSION))
        write_json(
            root / "manifest.json",
            dict(
                format=1,
                software=__version__,
                sha256={name: checksum(root / name) for name in FILES},
            ),
        )
        if training is not None:
            write_json(root / "training.local.json", training)
        root.replace(path)


def load_bundle(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != 1 or any(checksum(path / k) != manifest["sha256"][k] for k in FILES):
        raise ValueError("Invalid checkpoint format or checksum")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if config["feature_version"] != VERSION or not np.isfinite(config["threshold"]):
        raise ValueError("Invalid model configuration")
    vocab = json.loads((path / "vocabulary.json").read_text(encoding="utf-8"))
    states = []
    for name in ("scorer", "review"):
        with np.load(path / (name + ".npz"), allow_pickle=False) as data:
            state = unpack(data)
        state["counter"] = CountVectorizer(vocabulary=vocab[name])
        states.append(state)
    return states[0], states[1], config["threshold"]
