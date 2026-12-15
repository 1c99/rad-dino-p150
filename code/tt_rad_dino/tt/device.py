"""Device open / close for one p150, with the dispatch core type chosen by TT_DISPATCH_CORE_TYPE (auto | eth | worker).

Unset, it is `eth` under the simulator (TT_METAL_SIMULATOR set), which every committed ttsim run used, and `auto` on
hardware. `auto` follows the sam3 p150 template (refs/sam3-p150 tt/device_open.py): ETH dispatch when the tt-metal
tree has the Blackhole ETH-dispatch patch (marker in tt_metal/impl/dispatch/topology.cpp), else the stock worker
dispatch with a RuntimeWarning. The pinned v0.81.0-rc1 (18b718f8) has no such patch, so on a p150 `auto` opens with
worker dispatch, which takes one Tensix column (an 11 x 10 grid instead of 12 x 10). The device graph reads the grid
from the device. On ttsim, block 0 (fast, cxr_normal golden input) under worker dispatch gave PCC 0.9999563 against
the committed ETH run's 0.9999563 (packaging/evidence/dispatch/); the whole network has not run on worker dispatch.
`eth` forces ETH dispatch, `worker` the stock path. The mode used and the grid are reported in /info `device`.
"""

from __future__ import annotations

import contextlib
import os
import warnings
from pathlib import Path

WEIGHTS_ENV = "RAD_DINO_WEIGHTS"  # path to model.safetensors when the HF cache is not reachable (the sim VM)
DISPATCH_ENV = "TT_DISPATCH_CORE_TYPE"
DISPATCH_MODES = ("auto", "eth", "worker")
TRACE_REGION_ENV = "RAD_DINO_TRACE_REGION_SIZE"
ETH_PATCH_MARKER = "single_chip_arch_1cq_no_dispatch_s"


def _tt_metal_home() -> Path | None:
    if os.environ.get("TT_METAL_HOME"):
        return Path(os.environ["TT_METAL_HOME"])
    try:
        import ttnn

        return Path(ttnn.__file__).resolve().parents[2]
    except Exception:  # noqa: BLE001 -- no tree to probe means no patch
        return None


def eth_dispatch_available() -> bool:
    root = _tt_metal_home()
    try:
        return root is not None and ETH_PATCH_MARKER in (root / "tt_metal/impl/dispatch/topology.cpp").read_text(
            errors="ignore")
    except OSError:
        return False


def resolve_dispatch(value: str | None = None) -> str:
    """`eth` or `worker`: `value`, else TT_DISPATCH_CORE_TYPE, else eth on the simulator and auto on hardware."""
    mode = (value or os.environ.get(DISPATCH_ENV) or ("eth" if os.environ.get("TT_METAL_SIMULATOR") else "auto"))
    mode = mode.strip().lower()
    if mode not in DISPATCH_MODES:
        raise ValueError(f"{DISPATCH_ENV}={mode!r}: expected one of {DISPATCH_MODES}")
    if mode != "auto":
        return mode
    if eth_dispatch_available():
        return "eth"
    warnings.warn(f"{DISPATCH_ENV}=auto: tt-metal has no Blackhole ETH-dispatch patch "
                  "(tt_metal/impl/dispatch/topology.cpp), opening the p150 with worker dispatch (11 x 10 grid); "
                  f"set {DISPATCH_ENV}=eth to force ETH", RuntimeWarning, stacklevel=3)
    return "worker"


def device_open_kwargs(device_id: int = 0, trace_region_size: int | None = None) -> dict:
    """`trace_region_size` (else RAD_DINO_TRACE_REGION_SIZE, else 0) reserves the trace bank; passed only when > 0."""
    size = int(os.environ.get(TRACE_REGION_ENV, "0") if trace_region_size is None else trace_region_size)
    if size < 0:
        raise ValueError(f"{TRACE_REGION_ENV}={size}: expected >= 0")
    return {"device_id": device_id, "l1_small_size": 32768, **({"trace_region_size": size} if size else {})}


@contextlib.contextmanager
def open_p150(device_id: int = 0, dispatch: str | None = None, trace_region_size: int | None = None):
    import ttnn

    mode = resolve_dispatch(dispatch)
    kwargs = device_open_kwargs(device_id, trace_region_size)
    if mode == "eth":
        kwargs["dispatch_core_config"] = ttnn.DispatchCoreConfig(ttnn.DispatchCoreType.ETH)
    device = ttnn.open_device(**kwargs)
    try:
        yield device
    finally:
        ttnn.close_device(device)


def weights_path():
    p = os.environ.get(WEIGHTS_ENV)
    return None if p is None else os.path.expanduser(p)
