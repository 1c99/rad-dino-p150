"""Where the per-stage fp32 goldens live. The manifest ships with the tests; the tensors (about 160 MB per sample)
do not: `code/scripts/make_goldens.py` writes them to `$RAD_DINO_GOLDENS`, else `$RAD_DINO_DATA/goldens`, else
`~/.cache/tt_rad_dino/data/goldens`."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent / "tests" / "goldens" / "manifest.json"


def tensor_dir() -> Path:
    if os.environ.get("RAD_DINO_GOLDENS"):
        return Path(os.environ["RAD_DINO_GOLDENS"]).expanduser()
    return Path(os.environ.get("RAD_DINO_DATA", Path.home() / ".cache" / "tt_rad_dino" / "data")).expanduser() / "goldens"


def manifest_entry(sample: str) -> dict:
    samples = {s["name"]: s for s in json.loads(MANIFEST.read_text())["samples"]}
    if sample not in samples:
        raise KeyError(f"{sample} not in {MANIFEST.name} ({sorted(samples)})")
    return samples[sample]


def load(sample: str) -> dict:
    """The golden tensors of `sample`, after checking the file against the sha256 the manifest records for it."""
    from safetensors.torch import load_file

    entry = manifest_entry(sample)
    path = tensor_dir() / entry["file"]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != entry["file_sha256"]:
        raise ValueError(f"{path}: sha256 {h.hexdigest()} differs from {MANIFEST.name} ({entry['file_sha256']}); "
                         "regenerate it with code/scripts/make_goldens.py")
    return load_file(str(path))
