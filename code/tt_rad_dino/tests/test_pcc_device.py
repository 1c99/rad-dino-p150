"""Device per-stage PCC vs the phase-1 fp32 goldens, both precision profiles, plus negative controls.

Needs ttnn and a device (ttsim or a p150); skipped otherwise. Each case writes eval/sim/<profile>.<sample>.<mode>.json.
On the simulator one chained case takes 15-25 min, so run cases in parallel processes with -k, e.g.
    python -m pytest code/tt_rad_dino/tests/test_pcc_device.py -k "accurate and cxr_normal and chained"
"""

from __future__ import annotations

import json
import math

import pytest

pytestmark = pytest.mark.device
ttnn = pytest.importorskip("ttnn")

from tt_rad_dino.reference.rad_dino import load_reference  # noqa: E402
from tt_rad_dino.tt import stage_check as sc  # noqa: E402
from tt_rad_dino.tt.device import open_p150, weights_path  # noqa: E402

SAMPLES = ["cxr_normal", "cxr_pneumonia", "cxr_pneumonia_2"]  # validation split: fast's precision was tuned on these
HELDOUT = ["heldout_normal", "heldout_pneumonia"]  # held-out split (e2e_subsets.json): out-of-sample for the stage gates
PROFILES = ["accurate", "fast"]
GATES = json.loads(sc.GATES.read_text())


@pytest.fixture(scope="module")
def device():
    with open_p150() as dev:
        yield dev


@pytest.fixture(scope="module")
def ref():
    return load_reference(path=weights_path())


@pytest.mark.parametrize("sample", SAMPLES + HELDOUT)
@pytest.mark.parametrize("profile", PROFILES)
def test_chained(device, ref, profile, sample):
    r = sc.run_case(device, ref, profile, sample, "chained")
    assert r["stages"]["final_norm"]["pcc"] > 0, "readback is constant or empty"
    assert not sc.failures(r, GATES), sc.failures(r, GATES)


@pytest.mark.parametrize("profile", PROFILES)
def test_isolated(device, ref, profile):
    r = sc.run_case(device, ref, profile, "cxr_normal", "isolated")
    assert not sc.failures(r, GATES), sc.failures(r, GATES)


@pytest.mark.parametrize("profile", PROFILES)
def test_pad_keys_are_masked(device, ref, profile):
    r = sc.run_poison(device, ref, profile, "cxr_normal")
    assert r["rows"] == 1370, "logical length lost before readback"
    assert r["nan"]["nan_count"] > 0 or r["nan"]["max_abs_diff_real_rows"] > 0, "poison never reached SDPA: test is blind"
    assert r["finite_30"]["max_abs_diff_real_rows"] == 0.0, "pad keys leak into real tokens"


@pytest.mark.parametrize("profile", PROFILES)
def test_negative_control_perturbed_weights_fail(device, ref, profile):
    r = sc.run_case(device, ref, profile, "cxr_normal", "perturbed")
    assert sc.failures(r, GATES), "5 % weight noise passed every gate: the gates cannot see a real defect"


def test_negative_control_wrong_image_fails():
    """Device output of one sample scored against another sample's golden (a buffer / wiring mix-up)."""
    import torch

    path = sc.RESULTS / "accurate.cxr_normal.chained.final_norm.pt"
    if not path.exists():
        pytest.skip("needs test_chained[accurate-cxr_normal] first")
    m = sc.stage_metrics(sc.load_golden("cxr_pneumonia")["final_norm"], torch.load(path))
    g = GATES["stage_gates"]["accurate"]["final_norm"]
    assert m["pcc"] < g["pcc"] or m["nrmse"] > g["nrmse"] or math.isnan(m["pcc"])
