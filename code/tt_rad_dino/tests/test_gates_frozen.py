"""The device gates may tighten but never loosen after the freeze commit.

The freeze commit is fixed here, not read from the gates file, so editing the file cannot move the baseline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tt_rad_dino._vendor.tt_med_common.gates import (committed_json, loosened_e2e_gates, loosened_min_gates,
                                                     loosened_stage_gates)

GATES = Path(__file__).with_name("test_pcc_device.gates.json")
FREEZE_COMMIT = "73c8c7518d62023a61a2edef5a27e0804d4cff25"
E2E_GATES = Path(__file__).with_name("test_e2e_device.gates.json")
E2E_THRESHOLD_COMMIT = "02b11e8aa851075b50f8c4e00f9dbc5eb89d984b"  # thresholds committed before any run


def at(path: Path, commit: str) -> dict:
    frozen = committed_json(path, commit)
    if frozen is None:
        pytest.skip(f"needs the port's git checkout with commit {commit[:12]}")
    return frozen


def test_gates_never_loosened():
    current, frozen = json.loads(GATES.read_text()), at(GATES, FREEZE_COMMIT)
    assert current["frozen"] is True
    for profile, stages in frozen["stage_gates"].items():
        assert loosened_stage_gates(current["stage_gates"][profile], stages) == [], profile
    assert loosened_min_gates(current["task_gates"], frozen["task_gates"]) == []


def test_e2e_thresholds_never_loosened():
    current, first = json.loads(E2E_GATES.read_text())["gates"], at(E2E_GATES, E2E_THRESHOLD_COMMIT)["gates"]
    assert loosened_e2e_gates(current, first) == []
    for key, g in current.items():
        v = g["value_at_freeze"]
        assert v >= g["threshold"] if g["direction"] == "min" else v <= g["threshold"], f"{key} frozen value fails"
