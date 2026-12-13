"""Rebuild a valid `.pth` from an unzipped checkpoint folder.

A file written by `torch.save` is a zip archive, but it is not a normal zip: torch
reads it by looking for one specific entry (`<name>/data.pkl`) and then loading each
tensor from `<name>/data/<key>`. Unzipping it with a file manager gives you `data.pkl`
plus a `data/` folder, and torch refuses to load that.

This script zips the folder back up the way torch writes it: uncompressed entries,
all under a single top-level `<folder name>/` directory.

Usage:
    python fix_unzipped_checkpoint.py path/to/unzipped_folder [output.pth]

Default output: models/<folder name>.pth
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

REQUIRED = ("data.pkl", "version", "byteorder", ".format_version", "data")


def rebuild(folder: Path, output: Path) -> Path:
    missing = [name for name in REQUIRED if not (folder / name).exists()]
    if missing:
        raise SystemExit(
            f"{folder} does not look like an unzipped checkpoint: missing "
            f"{', '.join(missing)}."
        )

    prefix = folder.name
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    if not files:
        raise SystemExit(f"{folder} is empty.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for path in files:
            archive.write(path, arcname=f"{prefix}/{path.relative_to(folder).as_posix()}")
    return output


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2

    folder = Path(argv[1]).resolve()
    if not folder.is_dir():
        raise SystemExit(f"{folder} is not a folder.")

    output = (
        Path(argv[2]).resolve()
        if len(argv) > 2
        else Path(__file__).resolve().parent / "models" / f"{folder.name}.pth"
    )

    path = rebuild(folder, output)
    size = path.stat().st_size
    print(f"Wrote {path} ({size:,} bytes)")

    try:
        import torch

        obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            keys = list(obj.keys())
            print(f"torch.load reads it back: {len(keys)} entries, first keys {keys[:3]}")
        else:
            print(f"torch.load reads it back: {type(obj).__name__}")
    except ImportError:
        print("torch is not installed here, so the file was not test-loaded.")
    except Exception as exc:  # noqa: BLE001 - report, do not hide
        print(f"torch.load still fails ({type(exc).__name__}): {exc}")
        return 1

    print("Now move it into models/ and reload the app. Never unzip a .pth again.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
