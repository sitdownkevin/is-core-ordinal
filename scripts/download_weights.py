"""Retrieve a versioned checkpoint and verify both archive and parameter digests."""

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from is_core_ordinal import __version__
from is_core_ordinal.artifacts import FILES, checksum, load_bundle

RELEASES = "https://github.com/sitdownkevin/is-core-ordinal/releases/download"


def download(version, output):
    if not re.fullmatch(r"v\d+\.\d+\.\d+", version):
        raise ValueError("Expected a version of the form vX.Y.Z")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose an empty destination for the weights")
    output.parent.mkdir(exist_ok=True, parents=True)
    name = f"is-core-ordinal-{version}-weights.zip"
    with TemporaryDirectory(dir=output.parent) as tmp:
        archive = Path(tmp) / name
        with urlopen(f"{RELEASES}/{version}/SHA256SUMS", timeout=60) as response:
            digest, filename = response.read().decode("ascii").split()
        with urlopen(f"{RELEASES}/{version}/{name}", timeout=120) as response:
            archive.write_bytes(response.read())
        if name != filename or checksum(archive) != digest:
            raise ValueError("The release archive failed verification")
        folder = Path(tmp) / "weights"
        folder.mkdir()
        with ZipFile(archive) as z:
            for file in (*FILES, "manifest.json", "MODEL_CARD.md", "LICENSE"):
                (folder / file).write_bytes(z.read(file))
        load_bundle(folder)
        folder.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=f"v{__version__}")
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    download(args.version, args.output)
    print(f"Verified checkpoint in {args.output}")
