"""Every gate fails on NaN (I1): a comparison with NaN is False, so a gate written as a failure test passes it."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from tt_rad_dino._vendor.tt_med_common.gates import e2e_failures, loosened, worst
from tt_rad_dino.tt import stage_check as sc

NAN = math.nan
HERE = Path(__file__).resolve().parent
E2E = json.loads((HERE / "test_e2e_device.gates.json").read_text())["gates"]
STAGE = json.loads((HERE / "test_pcc_device.gates.json").read_text())


def at_threshold(split: str) -> dict:
    return {k.split(".", 1)[1]: g["threshold"] for k, g in E2E.items() if k.startswith(split + ".")}


@pytest.mark.parametrize("split", ["sample", "gate", "heldout"])
def test_e2e_metrics_at_threshold_pass(split):
    assert e2e_failures(E2E, split, at_threshold(split)) == []


@pytest.mark.parametrize("key", sorted(E2E))
def test_e2e_gate_fails_on_nan(key):
    split, metric = key.split(".", 1)
    assert e2e_failures(E2E, split, {**at_threshold(split), metric: NAN}) == [f"{key} = nan vs "
                                                                              f"{E2E[key]['direction']} "
                                                                              f"{E2E[key]['threshold']}"]


@pytest.mark.parametrize("key", sorted(E2E))
def test_e2e_gate_fails_on_a_missing_metric(key):
    split, metric = key.split(".", 1)
    metrics = at_threshold(split)
    del metrics[metric]
    assert any(key in f and "missing" in f for f in e2e_failures(E2E, split, metrics)), key


def test_e2e_split_without_gates_fails():
    assert e2e_failures(E2E, "no_such_split", {"cls_cosine": 1.0})


def stage_result(**over):
    stages = {s: {"pcc": 1.0, "nrmse": 0.0} for s in ("embeddings", "block05", "final_norm")}
    task = {"cls_cosine": 1.0, "patch_cosine_mean": 1.0}
    for k, v in over.items():
        (task if k in task else stages[k.split("__")[0]])[k if k in task else k.split("__")[1]] = v
    return {"profile": "fast", "stages": stages, "task": task}


def test_clean_stage_result_passes():
    assert sc.failures(stage_result(), STAGE) == []


@pytest.mark.parametrize("field", ["block05__pcc", "block05__nrmse", "final_norm__pcc", "cls_cosine",
                                   "patch_cosine_mean"])
def test_stage_gate_fails_on_nan(field):
    assert sc.failures(stage_result(**{field: NAN}), STAGE), field


def test_pcc_of_a_constant_readback_is_nan_and_fails():
    g = torch.randn(1, 10, 8)
    m = sc.stage_metrics(g, torch.zeros_like(g))
    assert math.isnan(m["pcc"])


@pytest.mark.parametrize("values", [[NAN, 0.99], [0.99, NAN]])
@pytest.mark.parametrize("direction", ["min", "max"])
def test_worst_propagates_nan_in_any_order(values, direction):
    assert math.isnan(worst(values, direction))


@pytest.mark.parametrize("direction", ["min", "max"])
def test_nan_threshold_counts_as_loosened(direction):
    assert loosened(NAN, 0.5, direction)


def test_smoke_compare_fails_on_nan():
    from tt_rad_dino.server.smoke_test import compare

    ref = json.loads((HERE.parent / "samples" / "cxr_normal.reference.json").read_text())
    body = {"cls": [NAN] * len(ref["cls"]["values"]), "probe": {"p_pneumonia": NAN}}
    _, fails = compare(body, ref, "tt")
    assert any("cls_cosine" in f for f in fails) and any("p_pneumonia" in f for f in fails)


@pytest.mark.parametrize("bad", ["cls", "patch"])
def test_api_raises_on_non_finite_output(bad):
    from tt_rad_dino.api import Probe, RadDino

    def encode(pixels):
        cls, patch = torch.ones(1, 768), torch.ones(1, 1369, 768)
        (cls if bad == "cls" else patch)[0, 5] = NAN
        return cls, patch

    m = RadDino(encode, lambda: None, backend="tt", profile="fast", weights={}, device={}, probe=Probe.load())
    with pytest.raises(RuntimeError, match=f"non-finite.*{bad}"):
        m(np.zeros((64, 64), np.uint8), return_patch_tokens=True)


@pytest.mark.parametrize("key", sorted(E2E))
@pytest.mark.parametrize("bad", [None, "0.9"], ids=["none", "str"])
def test_e2e_gate_fails_on_a_non_number_metric(key, bad):
    split, metric = key.split(".", 1)
    assert any(key in f and "not a number" in f for f in e2e_failures(E2E, split, {**at_threshold(split), metric: bad}))
