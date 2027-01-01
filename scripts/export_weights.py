"""Build a distributable checkpoint from verified inference parameters."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from is_core_ordinal import __version__
from is_core_ordinal.artifacts import FILES, checksum, load_bundle, save_bundle

ROOT = Path(__file__).resolve().parents[1]


def export(weights, output):
    model = load_bundle(weights)
    output.mkdir(parents=True, exist_ok=True)
    archive = output / f"is-core-ordinal-v{__version__}-weights.zip"
    with TemporaryDirectory(dir=output) as work:
        temp = Path(work) / archive.name
        bundle = Path(work) / "weights"
        save_bundle(bundle, model)
        with ZipFile(temp, "w", compression=ZIP_DEFLATED) as z:
            for name in (*FILES, "manifest.json"):
                z.write(bundle / name, name)
            z.write(ROOT / "docs/model_card.md", "MODEL_CARD.md")
            z.write(ROOT / "configs/CC-BY-4.0.txt", "LICENSE")
        temp.replace(archive)
    (output / "SHA256SUMS").write_text(f"{checksum(archive)}  {archive.name}\n", encoding="ascii")
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.weights, args.output))
