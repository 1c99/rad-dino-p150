"""The second fresh v2 sample of the second pre-registration (code/scripts/v2_fresh2.py): the committed sample is
the one the rule picks, it shares no image and no patient with anything this port scored, tuned or diagnosed on, and
the pre-registered verdict logic does what the prereg says."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "scripts"))
fresh2 = pytest.importorskip("v2_fresh2")
F = fresh2.F


def test_committed_sample_is_the_rule():
    doc = json.loads(fresh2.SAMPLE_JSON.read_text())
    rule = fresh2.select()
    assert doc["images"] == rule["images"] and doc["groups"] == rule["groups"]


def test_diagnosis_set_is_the_89_images_of_the_evidence():
    names = [f for _, f in fresh2.diagnosis_images()]
    assert len(names) == len(set(names)) == 89


def test_sample_is_disjoint_from_every_used_image():
    doc = fresh2.select()
    pool = {r["sha256"]: r for r in json.loads((ROOT / "eval" / "splits.json").read_text())["splits"]["heldout"]}
    subsets = json.loads((ROOT / "code" / "tt_rad_dino" / "tests" / "e2e_subsets.json").read_text())["splits"]
    first = json.loads(fresh2.FIRST_SAMPLE.read_text())["images"]
    used = {r["filename"] for rows in subsets.values() for r in rows} | {f for f, _ in F.DEV}
    used |= {im["filename"] for im in first} | {f for _, f in fresh2.diagnosis_images()}
    used_patients = {F.patient(f) for f in used}
    images = doc["images"]
    assert len(images) == 2 * F.PER_LABEL and len({im["patient"] for im in images}) == len(images)
    for im in images:
        assert im["sha256"] in pool and pool[im["sha256"]]["filename"] == im["filename"]
        assert im["filename"] not in used and im["patient"] not in used_patients
    for idx in doc["groups"].values():
        assert sorted(images[i]["label"] for i in idx) == [0, 0, 1, 1]
    assert sorted(i for idx in doc["groups"].values() for i in idx) == list(range(len(images)))


def _rows(verdicts: dict) -> list[dict]:
    """Synthetic rows: verdicts[(tag, split, metric)], every other row PASS."""
    out = []
    for tag in fresh2.TAGS:
        for split, metrics in (("fresh2_0", F.GROUP_METRICS), ("one:a", F.SINGLE_METRICS)):
            for m in metrics:
                out.append({"key": f"{tag}:{split}.{m}", "tag": tag, "split": split, "metric": m, "type": "x",
                            "verdict": verdicts.get((tag, split, m), "PASS")})
    return out


@pytest.mark.parametrize("case, want", [
    ({}, "PASS"),                                                                       # no power condition
    ({("fast_base", "one:a", "p_pneumonia_abs_err"): "FAIL"}, "PASS"),                  # a base fails: reported only
    ({("fast", "one:a", "p_pneumonia_abs_err"): "FAIL"}, "FAIL"),                       # P1 (and P2)
    ({("accurate", "fresh2_0", "cls_cosine"): "FAIL", ("accurate_base", "fresh2_0", "cls_cosine"): "FAIL"},
     "FAIL"),                                                                           # P1 alone
    ({("fast", "one:a", "cls_cosine"): "FAIL", ("fast_base", "one:a", "cls_cosine"): "FAIL",
      ("fast_0.1.0", "one:a", "cls_cosine"): "FAIL"}, "FAIL"),                          # failing everywhere: still P1
    ({("fast_0.1.0", "one:a", "cls_cosine"): "INCONCLUSIVE"}, "INCONCLUSIVE"),
    ({("accurate", "one:a", "patch_cosine_mean"): "NO-DATA", ("fast", "one:a", "cls_cosine"): "FAIL"},
     "INCONCLUSIVE"),
])
def test_preregistered_verdict(case, want):
    assert fresh2.verdict(_rows(case))["verdict"] == want


def test_pass_to_fail_lists_each_base():
    v = fresh2.verdict(_rows({("fast", "one:a", "cls_cosine"): "FAIL"}))
    assert v["P2_pass_to_fail"] == ["fast_base -> fast:one:a.cls_cosine", "fast_0.1.0 -> fast:one:a.cls_cosine"]
