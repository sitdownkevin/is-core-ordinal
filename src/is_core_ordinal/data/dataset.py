"""UTF-8 JSON Lines records and document identity checks."""

import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .preprocessing import prepare

DIMS = ("te", "ta")


def read_records(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    seen = set()
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["key"]
            if not isinstance(key, str) or not key.isascii() or not key.isalnum() or key in seen:
                raise ValueError(f"Invalid or duplicate paper key: {key!r}")
            seen.add(key)
            yield row
    if not seen:
        raise ValueError("Expected at least one paper")


def document(row):
    key = row["key"]
    if not isinstance(key, str) or not key.isascii() or not key.isalnum():
        raise ValueError("Expected an alphanumeric ASCII key")
    text = row["text"] if "text" in row else prepare(row["title"], row["body"])
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if not text.strip() or "ABSTRACT ONLY" in text[:100] or row.get("sha256", digest) != digest:
        raise ValueError(f"Missing full text or incorrect checksum for {key}")
    return dict(key=key, text=text, sha256=digest)


def papers(path, *, training=False):
    rows = []
    seen = set()
    for row in read_records(path):
        paper = document(row)
        if paper["sha256"] in seen:
            raise ValueError("Duplicate article text")
        seen.add(paper["sha256"])
        if training:
            for dim in DIMS:
                if type(row.get(dim)) is not int or row[dim] not in range(9):
                    raise ValueError("Training labels must be integer levels from 0 to 8")
                paper[dim] = row[dim]
            if "inner" in row:
                if type(row["inner"]) is not int or row["inner"] < 0:
                    raise ValueError("Invalid inner fold")
                paper["inner"] = row["inner"]
        elif {"te", "ta", "inner"} & row.keys():
            raise ValueError("Inference requires unlabeled documents")
        rows.append(paper)
    return rows


def save_records(path, records):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        name = temp.name
    try:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(name, "wt", encoding="utf-8") as stream:
            for record in records:
                print(json.dumps(record, allow_nan=False), file=stream)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
