"""The fresh v2 sample of the first pre-registration (code/scripts/v2_fresh.py): the committed sample is the
one the rule picks, it shares no image and no patient with anything this port scored or tuned on, and the
pre-registered verdict logic does what the prereg says."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "scripts"))
fresh = pytest.importorskip("v2_fresh")


def test_committed_sample_is_the_rule():
    doc = json.loads(fresh.SAMPLE_JSON.read_text())
    rule = fresh.select()
    assert doc["images"] == rule["images"] and doc["groups"] == rule["groups"]


def test_sample_is_disjoint_from_every_scored_or_dev_image():
    doc = fresh.select()
    pool = {r["sha256"]: r for r in json.loads((ROOT / "eval" / "splits.json").read_text())["splits"]["heldout"]}
    subsets = json.loads((ROOT / "code" / "tt_rad_dino" / "tests" / "e2e_subsets.json").read_text())["splits"]
    used = [(r["filename"], r["sha256"]) for rows in subsets.values() for r in rows] + list(fresh.DEV)
    used_patients = {fresh.patient(f) for f, _ in used}
    images = doc["images"]
    assert len(images) == 2 * fresh.PER_LABEL and len({im["patient"] for im in images}) == len(images)
    for im in images:
        assert im["sha256"] in pool and pool[im["sha256"]]["filename"] == im["filename"]
        assert im["sha256"] not in {s for _, s in used} and im["patient"] not in used_patients
    for idx in doc["groups"].values():
        assert sorted(images[i]["label"] for i in idx) == [0, 0, 1, 1]
    assert sorted(i for idx in doc["groups"].values() for i in idx) == list(range(len(images)))


def _rows(verdicts: dict) -> list[dict]:
    """Synthetic rows: verdicts[(tag, split, metric)], every other row PASS."""
    out = []
    for tag in fresh.SCORED:
        for split, metrics in (("fresh0", fresh.GROUP_METRICS), ("one:a", fresh.SINGLE_METRICS)):
            for m in metrics:
                v = verdicts.get((tag, split, m), "PASS")
                out.append({"key": f"{tag}:{split}.{m}", "tag": tag, "split": split, "metric": m, "type": "x",
                            "verdict": v})
    return out


@pytest.mark.parametrize("case, want", [
    ({("fast_0.1.0", "one:a", "cls_cosine"): "FAIL"}, "PASS"),
    ({}, "INCONCLUSIVE"),                                                      # old fast fails no CLS row: no power
    ({("fast_0.1.0", "one:a", "cls_cosine"): "FAIL", ("fast", "fresh0", "cls_cosine"): "FAIL"}, "FAIL"),   # P1
    ({("fast_0.1.0", "one:a", "cls_cosine"): "FAIL", ("fast", "one:a", "p_pneumonia_abs_err"): "FAIL"}, "FAIL"),  # P2
    ({("fast_0.1.0", "one:a", "cls_cosine"): "FAIL", ("fast_0.1.0", "one:a", "p_pneumonia_abs_err"): "FAIL",
      ("fast", "one:a", "p_pneumonia_abs_err"): "FAIL"}, "PASS"),             # failing in both: not PASS -> FAIL
    ({("fast_0.1.0", "one:a", "cls_cosine"): "FAIL", ("accurate", "fresh0", "cls_cosine"): "INCONCLUSIVE"},
     "INCONCLUSIVE"),
])
def test_preregistered_verdict(case, want):
    assert fresh.verdict(_rows(case), accurate_identical=True)["verdict"] == want


def test_accurate_must_be_bit_identical():
    rows = _rows({("fast_0.1.0", "one:a", "cls_cosine"): "FAIL"})
    assert fresh.verdict(rows, accurate_identical=False)["verdict"] == "FAIL"
