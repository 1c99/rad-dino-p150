"""The frozen gates separate the committed ttsim runs: every real run passes, the 5 % weight-noise control fails
the patch-cosine gates on their own (M4). Reads eval/sim/, which is not shipped; skipped without it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tt_rad_dino._vendor.tt_med_common.gates import passes

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[2] / "eval" / "sim"
E2E = json.loads((HERE / "test_e2e_device.gates.json").read_text())["gates"]
STAGE = json.loads((HERE / "test_pcc_device.gates.json").read_text())
PATCH_GATES = {k: g["threshold"] for k, g in E2E.items() if k.endswith(".patch_cosine_mean")}
PATCH_GATES["stage.task.patch_cosine_mean_min"] = STAGE["task_gates"]["patch_cosine_mean_min"]


def sim(name: str) -> dict:
    path = SIM / name
    if not path.is_file():
        pytest.skip(f"{path} not present (eval/ is not shipped)")
    return json.loads(path.read_text())


@pytest.mark.parametrize("profile", ["fast", "accurate"])
@pytest.mark.parametrize("gate", sorted(PATCH_GATES))
def test_patch_cosine_gate_fails_the_weight_noise_control(profile, gate):
    v = sim(f"{profile}.cxr_normal.perturbed.json")["task"]["patch_cosine_mean"]
    assert not passes(v, PATCH_GATES[gate], "min"), f"{gate} {PATCH_GATES[gate]} passes 5 % weight noise ({v})"


@pytest.mark.parametrize("gate", sorted(PATCH_GATES))
def test_patch_cosine_gate_passes_every_committed_real_run(gate):
    values = [sim(f"{p}.{s}.chained.json")["task"]["patch_cosine_mean"]
              for p in ("fast", "accurate") for s in ("cxr_normal", "cxr_pneumonia", "cxr_pneumonia_2")]
    values += [v for g in E2E.values() if g["metric"] == "mean_cosine" for v in g["by_profile"].values()]
    assert all(passes(v, PATCH_GATES[gate], "min") for v in values), (gate, min(values))
