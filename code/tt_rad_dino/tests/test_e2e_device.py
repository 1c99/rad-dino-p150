"""End to end on the `tt` backend through the production path (`RadDino.from_pretrained` + `__call__`), scored against
the fp32 CPU backend on the same inputs, with the gates of `test_e2e_device.gates.json`.

  sample   the shipped cxr_normal.jpeg: CLS cosine, per-image mean patch-token cosine, |p_pneumonia delta|
  gate     the eval subset of the gate split (e2e_subsets.json): min CLS cosine, min patch cosine, AUROC |delta|
  heldout  the same on the held-out split, which never chose the device precision

Needs ttnn and a device (ttsim or a p150), and for the split cases pyarrow plus the Kermany parquet shards
(downloaded at the pinned dataset revision). One image takes 25 to 55 min on ttsim, so run cases with -k:

    pytest code/tt_rad_dino/tests/test_e2e_device.py -k "sample and fast"

RAD_DINO_E2E_OUT names a directory for the per-case result JSON (default: the current directory).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.device
ttnn = pytest.importorskip("ttnn")

from tt_rad_dino import RadDino  # noqa: E402
from tt_rad_dino._vendor.tt_med_common.gates import e2e_failures, worst  # noqa: E402

HERE = Path(__file__).resolve().parent
GATES = json.loads((HERE / "test_e2e_device.gates.json").read_text())["gates"]
SUBSETS = json.loads((HERE / "e2e_subsets.json").read_text())
SAMPLE = HERE.parent / "samples" / "cxr_normal.jpeg"
PROFILES = ["fast", "accurate"]


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = s[y == 1], s[y == 0]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def failures(split: str, metrics: dict) -> list[str]:
    return e2e_failures(GATES, split, metrics)


def write(name: str, result: dict) -> None:
    out = Path(os.environ.get("RAD_DINO_E2E_OUT", "."))
    out.mkdir(parents=True, exist_ok=True)
    (out / f"e2e.{name}.json").write_text(json.dumps(result, indent=1) + "\n")


@pytest.fixture(scope="module")
def cpu():
    with RadDino.from_pretrained(backend="cpu_fp32", warmup=False) as m:
        yield m


def run(profile: str, images: list[bytes], cpu) -> tuple[list, list]:
    with RadDino.from_pretrained(backend="tt", profile=profile, warmup=False) as m:
        tt = [m(im, return_patch_tokens=True) for im in images]
    return tt, [cpu(im, return_patch_tokens=True) for im in images]


@pytest.mark.parametrize("profile", PROFILES)
def test_sample(profile, cpu):
    (tt,), (ref,) = run(profile, [SAMPLE.read_bytes()], cpu)
    metrics = {"cls_cosine": float(cosine(tt.cls, ref.cls)),
               "patch_cosine_mean": float(cosine(tt.patch, ref.patch).mean()),
               "p_pneumonia_abs_err": abs(tt.probe["p_pneumonia"] - ref.probe["p_pneumonia"])}
    write(f"sample.{profile}", {"profile": profile, "n": 1, "input": SAMPLE.name, "metrics": metrics,
                                "tt": {k: v for k, v in tt.to_dict().items() if k not in ("timing_ms", "patch_tokens")},
                                "fail": failures("sample", metrics)})
    assert not failures("sample", metrics), failures("sample", metrics)


@pytest.mark.parametrize("split", ["gate", "heldout"])
@pytest.mark.parametrize("profile", PROFILES)
def test_split(profile, split, cpu):
    pytest.importorskip("pyarrow")
    sys.path.insert(0, str(HERE.parents[1] / "scripts"))
    import kermany

    rows = SUBSETS["splits"][split]
    recs = [kermany.by_filename(r["kermany_split"])[r["filename"]] for r in rows]
    assert [r.sha256 for r in recs] == [r["sha256"] for r in rows], "dataset bytes differ from the pinned subset"
    tt, ref = run(profile, [r.data for r in recs], cpu)
    y = np.array([r.label for r in recs])
    logit = lambda outs: np.array([o.probe["logit"] for o in outs])  # noqa: E731
    cls_cos = [float(cosine(a.cls, b.cls)) for a, b in zip(tt, ref)]
    patch_cos = [float(cosine(a.patch, b.patch).mean()) for a, b in zip(tt, ref)]
    metrics = {"cls_cosine": worst(cls_cos, "min"), "patch_cosine_mean": worst(patch_cos, "min"),
               "auroc_abs_delta": abs(auroc(y, logit(tt)) - auroc(y, logit(ref)))}
    write(f"{split}.{profile}", {"profile": profile, "n": len(recs), "images": [r["filename"] for r in rows],
                                 "metrics": metrics, "cls_cosine": cls_cos, "patch_cosine_mean": patch_cos,
                                 "fail": failures(split, metrics)})
    assert not failures(split, metrics), failures(split, metrics)
