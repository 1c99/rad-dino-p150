"""Dump every reference stage for fixed samples to the golden dir (tt_rad_dino.goldens) and the manifest to tests/goldens/.

Per sample: <name>.safetensors with input, patch_embed, embeddings, blockNN.attn / blockNN.mlp / blockNN, final_norm
(all float32, batch 1). manifest.json (committed) records each file's sha256 and each tensor's shape, sha256 and
summary stats, so a regenerated golden can be checked without the >5 MB tensor files.

    python code/scripts/make_goldens.py                    # every sample
    python code/scripts/make_goldens.py --only heldout_normal  # just these; other manifest entries stay as they are

The heldout_* samples come from the held-out split's e2e subset (tests/e2e_subsets.json), which never chose a precision.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parent))
import kermany  # noqa: E402

from tt_rad_dino.host.preprocess import preprocess  # noqa: E402
from tt_rad_dino.reference.rad_dino import WEIGHTS_REPO, WEIGHTS_REVISION, load_reference  # noqa: E402

from tt_rad_dino.goldens import MANIFEST, tensor_dir  # noqa: E402

GOLDENS = tensor_dir()
THREADS = 12
SAMPLES = {
    "cxr_normal": ("validation", "NORMAL2-IM-1437-0001.jpeg"),
    "cxr_pneumonia": ("validation", "person1946_bacteria_4874.jpeg"),
    "cxr_pneumonia_2": ("validation", "person1952_bacteria_4883.jpeg"),
    "heldout_normal": ("test", "NORMAL2-IM-0171-0001.jpeg"),
    "heldout_pneumonia": ("test", "person126_bacteria_600.jpeg"),
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summary(t: torch.Tensor) -> dict:
    a = t.detach().contiguous().numpy()
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
        "mean": float(a.mean(dtype=np.float64)),
        "std": float(a.std(dtype=np.float64)),
        "absmax": float(np.abs(a).max()),
    }


def merge_manifest(old: dict, entries: list[dict]) -> dict:
    """`old` with each entry of `entries` replacing the sample of the same name, or appended after the others."""
    out = copy.deepcopy(old)
    names = [s["name"] for s in out["samples"]]
    for e in entries:
        if e["name"] in names:
            out["samples"][names.index(e["name"])] = e
        else:
            out["samples"].append(e)
            names.append(e["name"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=sorted(SAMPLES), help="regenerate just these samples")
    only = ap.parse_args().only
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    GOLDENS.mkdir(parents=True, exist_ok=True)
    model = load_reference()
    entries = []
    for name, (split, filename) in SAMPLES.items():
        if only and name not in only:
            continue
        rec = kermany.by_filename(split)[filename]
        pixels = torch.from_numpy(preprocess(rec.data))[None]
        with torch.inference_mode():
            stages = {k: v.contiguous() for k, v in model(pixels, capture=True).stages.items()}
        path = GOLDENS / f"{name}.safetensors"
        save_file(stages, str(path), metadata={"provenance": json.dumps(  # one key: safetensors writes multi-key metadata in random order
            {"weights": f"{WEIGHTS_REPO}@{WEIGHTS_REVISION}", "image_sha256": rec.sha256}, sort_keys=True)})
        entries.append({
            "name": name,
            "file": path.name,
            "file_sha256": file_sha256(path),
            "file_bytes": path.stat().st_size,
            "image": {"source": f"{kermany.DATASET_REPO}@{kermany.DATASET_REVISION}", "split": split,
                      "filename": filename, "sha256": rec.sha256, "label": kermany.LABELS[rec.label]},
            "tensors": {k: summary(v) for k, v in stages.items()},
        })
        print(f"{name}: {len(stages)} stages, {path.stat().st_size / 1e6:.1f} MB, sha256 {entries[-1]['file_sha256'][:12]}")
    manifest = {
        "weights": {"repo": WEIGHTS_REPO, "revision": WEIGHTS_REVISION},
        "generator": "code/scripts/make_goldens.py",
        "env": {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
                "machine": f"{platform.system()} {platform.machine()}", "torch_threads": THREADS},
        "note": "Tensor sha256 values are bit-exact for this env; another BLAS or thread count can change low bits. "
                "Compare by PCC/cosine across machines.",
        "samples": entries,
    }
    if only:
        manifest = merge_manifest(json.loads(MANIFEST.read_text()), entries)
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
