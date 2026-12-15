"""Eval embedding cache and gate-freeze provenance (M8, M9): a cache entry is reused only for the same encoder
(profile tag, weights revision, encoder code), results say whether they came from the cache, the freeze refuses
cached sources, and every gate records the commit of each profile's source file."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SAMPLE = (HERE.parent / "samples" / "cxr_normal.jpeg").read_bytes()
sys.path.insert(0, str(HERE.parents[1] / "scripts"))


@pytest.fixture
def ev(tmp_path, monkeypatch):
    import eval as ev

    monkeypatch.setattr(ev, "CACHE", tmp_path / "cache")
    return ev


def encoder(value: float):
    def encode(pixels):
        return torch.full((pixels.shape[0], 768), value), torch.full((pixels.shape[0], 1369, 768), value)

    return encode


RECS = [types.SimpleNamespace(sha256="a" * 64, data=SAMPLE)]


def test_same_encoder_reuses_the_cache(ev):
    assert ev.encode_split("tt_fast", encoder(1.0), "gate", RECS, keep_patch=False)["cached"] is False
    again = ev.encode_split("tt_fast", encoder(2.0), "gate", RECS, keep_patch=False)
    assert again["cached"] is True and again["cls"][0, 0] == 1.0


def test_other_weights_revision_does_not_reuse_the_cache(ev, monkeypatch):
    ev.encode_split("tt_fast", encoder(1.0), "gate", RECS, keep_patch=False)
    monkeypatch.setattr(ev, "WEIGHTS_REVISION", "0" * 40)
    out = ev.encode_split("tt_fast", encoder(2.0), "gate", RECS, keep_patch=False)
    assert out["cached"] is False and out["cls"][0, 0] == 2.0


def test_changed_encoder_code_does_not_reuse_the_cache(ev, monkeypatch, tmp_path):
    code = tmp_path / "model.py"
    code.write_text("v1")
    monkeypatch.setattr(ev, "ENCODER_CODE", (code,), raising=False)
    ev.encode_split("tt_fast", encoder(1.0), "gate", RECS, keep_patch=False)
    code.write_text("v2")
    out = ev.encode_split("tt_fast", encoder(2.0), "gate", RECS, keep_patch=False)
    assert out["cached"] is False and out["cls"][0, 0] == 2.0


def load_freeze():
    path = ROOT / "packaging" / "freeze_e2e_gates.py"
    if not path.is_file():
        pytest.skip("packaging/ is not shipped")
    spec = importlib.util.spec_from_file_location("freeze_e2e_gates", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_root(tmp_path: Path, cached: bool | None) -> Path:
    vs = {"cls_cosine": {"min": 0.9999}, "patch_cosine_per_image_mean": {"min": 0.9999}, "auroc_delta": 0.0}
    for p in ("fast", "accurate"):
        for split, rel in (("gate", f"eval/results_tt_{p}.json"), ("heldout", f"eval/results_tt_{p}_heldout.json")):
            entry = {"vs_cpu_fp32": vs, **({} if cached is None else {"cached": cached})}
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text(json.dumps({"splits": {split: entry}}))
        rel = tmp_path / f"packaging/evidence/e2e.sample.{p}.json"
        rel.parent.mkdir(parents=True, exist_ok=True)
        rel.write_text(json.dumps({"metrics": {"cls_cosine": 0.9999, "patch_cosine_mean": 0.9999,
                                               "p_pneumonia_abs_err": 0.001}}))
    gates = tmp_path / "gates.json"
    gates.write_text((HERE / "test_e2e_device.gates.json").read_text())
    return gates


def test_freeze_refuses_a_cached_source(tmp_path, monkeypatch):
    fr = load_freeze()
    monkeypatch.setattr(fr, "ROOT", tmp_path)
    fake_root(tmp_path, cached=True)
    with pytest.raises(SystemExit, match="cache"):
        fr.sources("fast")


def test_freeze_records_the_commit_of_each_profile(tmp_path, monkeypatch):
    fr = load_freeze()
    monkeypatch.setattr(fr, "ROOT", tmp_path)
    monkeypatch.setattr(fr, "GATES", fake_root(tmp_path, cached=False))
    monkeypatch.setattr(fr, "commit_of", lambda rel: f"{'f' if '_fast' in rel or '.fast' in rel else 'a'}{'0' * 39} "
                                                     "2026-10-22T09:41:55+09:00")
    fr.main()
    for key, g in json.loads(fr.GATES.read_text())["gates"].items():
        assert g["source_commit"] == {"fast": "f" + "0" * 39, "accurate": "a" + "0" * 39}, key
