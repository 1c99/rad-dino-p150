"""Write code/tt_rad_dino/samples/<name>.jpeg (byte-exact from the pinned Kermany mirror) and <name>.reference.json.

The reference JSON holds what the fp32 CPU reference produces for the sample: the full CLS embedding, patch-token
summaries, and the linear-probe pneumonia probability from the shipped probe, code/tt_rad_dino/probe/pneumonia_probe.json.

    python code/scripts/make_samples.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import kermany  # noqa: E402

from tt_rad_dino.host.preprocess import preprocess  # noqa: E402
from tt_rad_dino.reference.rad_dino import WEIGHTS_REPO, WEIGHTS_REVISION, load_reference  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "code" / "tt_rad_dino" / "samples"
PROBE = ROOT / "code" / "tt_rad_dino" / "probe" / "pneumonia_probe.json"
SAMPLE_FILES = {
    "cxr_normal": ("validation", "NORMAL2-IM-1437-0001.jpeg"),
    "cxr_pneumonia": ("validation", "person1946_bacteria_4874.jpeg"),
}


def sha256(a: np.ndarray | bytes) -> str:
    return hashlib.sha256(a if isinstance(a, bytes) else np.ascontiguousarray(a).tobytes()).hexdigest()


def main() -> None:
    torch.set_num_threads(12)
    SAMPLES.mkdir(exist_ok=True)
    model = load_reference()
    probe = json.loads(PROBE.read_text()) if PROBE.exists() else None
    for name, (split, filename) in SAMPLE_FILES.items():
        rec = kermany.by_filename(split)[filename]
        path = SAMPLES / f"{name}.jpeg"
        path.write_bytes(rec.data)
        pixels = preprocess(path)
        with torch.inference_mode():
            out = model(torch.from_numpy(pixels)[None])
        cls = out.cls[0].numpy()
        patch = out.patch[0].numpy()
        ref = {
            "input": {"file": path.name, "sha256": rec.sha256, "source": f"{kermany.DATASET_REPO}@{kermany.DATASET_REVISION}",
                      "split": split, "filename": filename, "label": kermany.LABELS[rec.label]},
            "weights": {"repo": WEIGHTS_REPO, "revision": WEIGHTS_REVISION},
            "backend": "cpu_fp32 (RadDinoReference, torch.float32, CPU)",
            "torch": torch.__version__,
            "preprocessed": {"shape": list(pixels.shape), "sha256_fp32": sha256(pixels),
                             "mean": float(pixels.mean()), "std": float(pixels.std())},
            "cls": {"shape": list(cls.shape), "norm": float(np.linalg.norm(cls)), "values": cls.tolist()},
            "patch_tokens": {"shape": list(patch.shape), "mean_norm": float(np.linalg.norm(patch, axis=1).mean()),
                             "mean": float(patch.mean()), "std": float(patch.std())},
        }
        if probe:
            z = float(np.dot(probe["coef"], (cls - probe["mean"]) / probe["scale"]) + probe["intercept"])
            ref["probe"] = {"file": str(PROBE.relative_to(ROOT)), "logit": z, "p_pneumonia": 1 / (1 + np.exp(-z))}
        (SAMPLES / f"{name}.reference.json").write_text(json.dumps(ref, indent=1) + "\n")
        print(name, rec.sha256[:12], "cls_norm=%.4f" % ref["cls"]["norm"], "p=%s" % ref.get("probe", {}).get("p_pneumonia"))


if __name__ == "__main__":
    main()
