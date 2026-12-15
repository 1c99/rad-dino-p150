"""The committed golden manifest guards the golden tensors that the device gates compare against (M3)."""

from __future__ import annotations

import torch
from safetensors.torch import save_file
import pytest

from tt_rad_dino import goldens


def test_a_golden_file_that_differs_from_the_manifest_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("RAD_DINO_GOLDENS", str(tmp_path))
    save_file({"input": torch.zeros(1, 3, 518, 518)}, str(tmp_path / "cxr_normal.safetensors"))
    with pytest.raises(ValueError, match="sha256"):
        goldens.load("cxr_normal")


def test_an_unknown_sample_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("RAD_DINO_GOLDENS", str(tmp_path))
    with pytest.raises(KeyError, match="not in"):
        goldens.load("cxr_unknown")


def test_merge_keeps_existing_entries_and_appends_new():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import make_goldens

    old = {"note": "n", "samples": [{"name": "a", "file_sha256": "1"}, {"name": "b", "file_sha256": "2"}]}
    new = make_goldens.merge_manifest(old, [{"name": "b", "file_sha256": "3"}, {"name": "c", "file_sha256": "4"}])
    assert [(s["name"], s["file_sha256"]) for s in new["samples"]] == [("a", "1"), ("b", "3"), ("c", "4")]
    assert new["note"] == "n"
    assert old["samples"][1]["file_sha256"] == "2", "input manifest mutated"


def test_heldout_goldens_come_from_the_heldout_split():
    import json

    rows = {r["filename"] for r in json.loads((goldens.MANIFEST.parents[1] / "e2e_subsets.json").read_text())["splits"]["heldout"]}
    names = {s["name"]: s["image"]["filename"] for s in json.loads(goldens.MANIFEST.read_text())["samples"]}
    assert {names["heldout_normal"], names["heldout_pneumonia"]} <= rows
