"""RAD-DINO adapter of cleanroom_v2.py: the e2e splits of test_e2e_device.py, with its metrics.

Every split goes through the production `RadDino.__call__` (preprocess, encoder, shipped probe). ref_fp32 is the
cpu_fp32 backend; ref_bf16 is the same reference module loaded in bfloat16 with bfloat16 pixels."""

from __future__ import annotations

import hashlib
import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from tt_rad_dino import RadDino
from tt_rad_dino._vendor.tt_med_common import gates_v2, refmanifest  # noqa: F401  (used by cleanroom_v2.py)
from tt_rad_dino._vendor.tt_med_common.gates import worst
from tt_rad_dino.reference.rad_dino import load_reference

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kermany  # noqa: E402

PORT = "rad-dino-p150"
PROFILES = ("fast", "accurate")
SPLITS = ("sample", "gate", "heldout")
METRICS = {"sample": ("cls_cosine", "patch_cosine_mean", "p_pneumonia_abs_err"),
           "gate": ("cls_cosine", "patch_cosine_mean", "auroc_abs_delta"),
           "heldout": ("cls_cosine", "patch_cosine_mean", "auroc_abs_delta")}
PKG = Path(__file__).resolve().parents[1] / "tt_rad_dino"
SUBSETS = json.loads((PKG / "tests" / "e2e_subsets.json").read_text())


@dataclass(frozen=True)
class Split:
    name: str
    names: tuple[str, ...]
    images: tuple[bytes, ...]
    labels: tuple[int, ...]

    def describe(self) -> dict:
        return {"n": len(self.names), "images": list(self.names), "labels": list(self.labels),
                "sha256": [hashlib.sha256(b).hexdigest() for b in self.images]}


def load_split(split: str) -> Split:
    if split == "sample":
        return Split(split, ("cxr_normal.jpeg",), ((PKG / "samples" / "cxr_normal.jpeg").read_bytes(),), (0,))
    rows = SUBSETS["splits"][split]
    recs = [kermany.by_filename(r["kermany_split"])[r["filename"]] for r in rows]
    if [r.sha256 for r in recs] != [r["sha256"] for r in rows]:
        raise ValueError(f"{split}: dataset bytes differ from the pinned subset")
    return Split(split, tuple(r["filename"] for r in rows), tuple(r.data for r in recs), tuple(r.label for r in recs))


def _encode_all(model: RadDino, s: Split) -> dict[str, torch.Tensor]:
    outs = [model(im, return_patch_tokens=True) for im in s.images]
    return {"cls": torch.from_numpy(np.stack([o.cls for o in outs])),
            "patch": torch.from_numpy(np.stack([o.patch for o in outs])),
            "logit": torch.tensor([o.probe["logit"] for o in outs], dtype=torch.float64)}


def reference(dtype: torch.dtype):
    model = RadDino.from_pretrained(backend="cpu_fp32", warmup=False)
    if dtype == torch.bfloat16:
        path, _ = RadDino.resolve_weights()
        ref = load_reference(torch.bfloat16, path)

        @torch.inference_mode()
        def encode(pixels: torch.Tensor):
            out = ref(pixels.to(torch.bfloat16))
            return out.cls.float(), out.patch.float()

        model._encode = encode
    return lambda s: _encode_all(model, s)


@contextmanager
def device(profile: str):
    with RadDino.from_pretrained(backend="tt", profile=profile, warmup=False) as m:
        yield lambda s: _encode_all(m, s)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> np.ndarray:
    a, b = a.double().numpy(), b.double().numpy()
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def metrics(out: dict, ref: dict, s: Split) -> dict[str, float]:
    """The metrics of test_e2e_device.py, of `out` against ref_fp32."""
    cls = [float(c) for c in _cosine(out["cls"], ref["cls"])]
    patch = [float(_cosine(a, b).mean()) for a, b in zip(out["patch"], ref["patch"])]
    m = {"cls_cosine": worst(cls, "min"), "patch_cosine_mean": worst(patch, "min")}
    if s.name == "sample":
        p = lambda logit: 1.0 / (1.0 + np.exp(-float(logit)))  # noqa: E731
        m["p_pneumonia_abs_err"] = abs(p(out["logit"][0]) - p(ref["logit"][0]))
    else:
        y = np.array(s.labels)
        m["auroc_abs_delta"] = abs(_auroc(y, out["logit"].double().numpy()) - _auroc(y, ref["logit"].double().numpy()))
    return m


def synthetic_split(split: str) -> Split:
    n = 1 if split == "sample" else 4
    return Split(split, tuple(f"x{i}" for i in range(n)), (b"",) * n, (0, 1, 0, 1)[:n])


def synthetic_outputs(split: str) -> dict[str, torch.Tensor]:
    g, n = torch.Generator().manual_seed(0), len(synthetic_split(split).names)
    return {"cls": torch.randn(n, 768, generator=g), "patch": torch.randn(n, 6, 768, generator=g),
            "logit": torch.randn(n, generator=g)}
