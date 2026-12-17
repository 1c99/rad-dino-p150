"""Device open / close for one p150: `tt_med_common.device` (vendored under `tt_rad_dino._vendor`), which picks the
dispatch core type from TT_DISPATCH_CORE_TYPE (auto | eth | worker; eth under the simulator, auto on hardware, and
auto means the stock worker dispatch, an 11 x 10 grid, on the pinned 18b718f8), plus this port's environment:
RAD_DINO_TRACE_REGION_SIZE reserves the trace bank and RAD_DINO_WEIGHTS points at model.safetensors.

On ttsim, block 0 (fast, cxr_normal golden input) under worker dispatch gave PCC 0.9999563 against the committed ETH
run's 0.9999563 (packaging/evidence/dispatch/). The mode used and the grid are reported in /info `device`.
"""

from __future__ import annotations

import os

from tt_rad_dino._vendor.tt_med_common import device as _device
from tt_rad_dino._vendor.tt_med_common.device import resolve_dispatch  # noqa: F401  (this module is the port's API)

WEIGHTS_ENV = "RAD_DINO_WEIGHTS"  # path to model.safetensors when the HF cache is not reachable (the sim VM)
TRACE_REGION_ENV = "RAD_DINO_TRACE_REGION_SIZE"


def _trace_region(size: int | None) -> int:
    size = int(os.environ.get(TRACE_REGION_ENV, "0") if size is None else size)
    if size < 0:
        raise ValueError(f"{TRACE_REGION_ENV}={size}: expected >= 0")
    return size


def device_open_kwargs(device_id: int = 0, trace_region_size: int | None = None) -> dict:
    """`trace_region_size` (else RAD_DINO_TRACE_REGION_SIZE, else 0) reserves the trace bank; passed only when > 0."""
    return _device.device_open_kwargs(device_id, _trace_region(trace_region_size))


def open_p150(device_id: int = 0, dispatch: str | None = None, trace_region_size: int | None = None):
    return _device.open_p150(device_id, dispatch, _trace_region(trace_region_size))


def weights_path():
    p = os.environ.get(WEIGHTS_ENV)
    return None if p is None else os.path.expanduser(p)
