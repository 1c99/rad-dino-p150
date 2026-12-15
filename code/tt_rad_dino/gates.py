"""Gate checks shared by the device tests and the freeze script. Every check is written as a pass test that needs
finite numbers: a comparison with NaN is False, so a gate written as a failure test (`v < threshold`) passes NaN."""

from __future__ import annotations

import math
import numbers


def passes(value: float, threshold: float, direction: str) -> bool:
    """`value` meets a `direction` ("min" or "max") gate at `threshold`; never true for a non-finite number."""
    if not (math.isfinite(value) and math.isfinite(threshold)):
        return False
    return value >= threshold if direction == "min" else value <= threshold


def e2e_failures(gates: dict, split: str, metrics: dict) -> list[str]:
    """Failed gates of `test_e2e_device.gates.json` (its "gates" dict) for one split's metrics. A gate whose metric is
    missing fails, and so does a split with no gate, so a renamed metric or split cannot pass by applying nothing."""
    out = []
    ran = 0
    for key, g in gates.items():
        prefix, _, metric = key.partition(".")
        if prefix != split:
            continue
        ran += 1
        if metric not in metrics:
            out.append(f"{key}: metric {metric!r} missing")
            continue
        v = metrics[metric]
        if isinstance(v, bool) or not isinstance(v, numbers.Real):
            out.append(f"{key}: metric {metric!r} = {v!r} is not a number")
            continue
        if not passes(v, g["threshold"], g["direction"]):
            out.append(f"{key} = {v:.6g} vs {g['direction']} {g['threshold']}")
    if not ran:
        out.append(f"split {split!r}: no gate")
    return out


def worst(values, direction: str) -> float:
    """The value of `values` closest to failing a gate of `direction`; NaN when any value is NaN."""
    values = [float(v) for v in values]
    if any(math.isnan(v) for v in values):
        return math.nan
    return (min if direction == "min" else max)(values)


def loosened(now: float, was: float, direction: str) -> bool:
    """True when threshold `now` lets through more than threshold `was`, or either is not finite."""
    return not passes(now, was, direction)
