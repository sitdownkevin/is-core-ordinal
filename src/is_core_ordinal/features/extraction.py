"""Stage independent encoders so that each can run on its own host."""

import gc
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import yaml

RUBRIC = {
    "statistics": (23,),
    "te_rubric": (39,),
    "ta_rubric": (46,),
    "passage_logits": (9,),
    **{f"ta_last_{i}": (5120,) for i in (31, 47, 55, 63)},
    **{f"{d}_mean_{i}": (5120,) for d in ("te", "ta") for i in (31, 47)},
}
SHAPES = {
    "rubric": RUBRIC,
    "prior": {"prior_logits": (9,), **{f"prior{i}": (4096,) for i in (1, 3, 4)}},
    "nli": {"entailment": (2, 3)},
}
VERSION = 1


def load_encoder(stage, path):
    if stage == "rubric":
        from .rubric_evidence import RubricEncoder

        return RubricEncoder(path)
    if stage == "prior":
        from .prior_work import PriorEncoder

        return PriorEncoder(path)
    from .entailment import EntailmentEncoder

    return EntailmentEncoder(path)


def validate(stage, values):
    for name, shape in SHAPES[stage].items():
        array = values[name]
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid {stage} feature: {name}")


def read_stage(row, root, stage):
    path = Path(root) / f"{row['key']}.{stage}.npz"
    with np.load(path, allow_pickle=False) as cache:
        if (
            cache["version"].item() != VERSION
            or cache["key"].item() != row["key"]
            or cache["sha256"].item() != row["sha256"]
        ):
            raise ValueError(f"Incompatible cache: {path}")
        values = {k: cache[k] for k in SHAPES[stage]}
    validate(stage, values)
    return values


def write_stage(row, root, stage, values):
    validate(stage, values)
    path = Path(root) / f"{row['key']}.{stage}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        with name.open("wb") as stream:
            np.savez_compressed(
                stream, key=row["key"], sha256=row["sha256"], version=VERSION, **values
            )
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def extract(rows, root, config, stages=None):
    config = Path(config)
    paths = yaml.safe_load(config.read_text(encoding="utf-8"))
    for stage in stages or SHAPES:
        encoder = None
        for row in rows:
            target = Path(root) / f"{row['key']}.{stage}.npz"
            if target.exists():
                read_stage(row, root, stage)
                continue
            if encoder is None:
                encoder = load_encoder(stage, config.parent / paths[stage])
            write_stage(row, root, stage, encoder(row["text"]))
        del encoder
        gc.collect()


def load_features(rows, root):
    arrays = {}
    for row in rows:
        for stage in SHAPES:
            for name, value in read_stage(row, root, stage).items():
                arrays.setdefault(name, []).append(value)
    from .representation import assemble

    return assemble({name: np.stack(values) for name, values in arrays.items()})
