"""The device gates may tighten but never loosen after the freeze commit.

The freeze commit is fixed here, not read from the gates file, so editing the file cannot move the baseline."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tt_rad_dino.gates import loosened

GATES = Path(__file__).with_name("test_pcc_device.gates.json")
FREEZE_COMMIT = "e955b2b703e2930605ce3a75ae6698c968ae3064"


def frozen_gates() -> tuple[dict, dict]:
    current = json.loads(GATES.read_text())
    try:
        top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=GATES.parent, text=True,
                                      stderr=subprocess.DEVNULL).strip()
        rel = GATES.resolve().relative_to(Path(top).resolve())
        frozen = subprocess.check_output(["git", "show", f"{FREEZE_COMMIT}:{rel}"], cwd=GATES.parent, text=True,
                                         stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        pytest.skip("needs the port's git checkout with the freeze commit")
    return current, json.loads(frozen)


def test_gates_never_loosened():
    current, frozen = frozen_gates()
    assert current["frozen"] is True
    for profile, stages in frozen["stage_gates"].items():
        for stage, g in stages.items():
            now = current["stage_gates"][profile][stage]
            assert now["pcc"] >= g["pcc"], f"{profile}/{stage} pcc gate loosened"
            assert now["nrmse"] <= g["nrmse"], f"{profile}/{stage} nrmse gate loosened"
    for k, v in frozen["task_gates"].items():
        assert current["task_gates"][k] >= v, f"task gate {k} loosened"


E2E_GATES = Path(__file__).with_name("test_e2e_device.gates.json")
E2E_THRESHOLD_COMMIT = "bdfec9ef9df3cb92ca3fddbc884c96b521889984"  # thresholds committed before any run


def test_e2e_thresholds_never_loosened():
    current = json.loads(E2E_GATES.read_text())["gates"]
    try:
        top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=E2E_GATES.parent, text=True,
                                      stderr=subprocess.DEVNULL).strip()
        rel = E2E_GATES.resolve().relative_to(Path(top).resolve())
        first = json.loads(subprocess.check_output(["git", "show", f"{E2E_THRESHOLD_COMMIT}:{rel}"],
                                                   cwd=E2E_GATES.parent, text=True, stderr=subprocess.DEVNULL))["gates"]
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        pytest.skip("needs the port's git checkout with the threshold commit")
    assert set(current) >= set(first), "an e2e gate was removed"
    for key, g in first.items():
        now = current[key]
        assert now["direction"] == g["direction"], key
        assert not loosened(now["threshold"], g["threshold"], g["direction"]), f"{key} threshold loosened"
        v = now["value_at_freeze"]
        assert v >= now["threshold"] if g["direction"] == "min" else v <= now["threshold"], f"{key} frozen value fails"
