"""The traced encoder gives the untraced encoder's bits, for two images through one capture.

Needs fast dispatch (no TT_METAL_SLOW_DISPATCH_MODE): slow dispatch refuses begin_trace_capture. On ttsim, fast
dispatch opens only with worker dispatch cores (TT_DISPATCH_CORE_TYPE=worker). RAD_DINO_TRACE_BLOCKS (default 12)
shortens the network for the simulator; at 12 the untraced side is the shipped `TtRadDino.forward`.
RAD_DINO_TRACE_OUT, when set, receives the comparison as JSON.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from tt_rad_dino.host.preprocess import preprocess  # noqa: E402
from tt_rad_dino.reference.rad_dino import NUM_LAYERS, load_reference  # noqa: E402
from tt_rad_dino.tt.device import open_p150, resolve_dispatch, weights_path  # noqa: E402
from tt_rad_dino.tt.model import TtRadDino, im2col  # noqa: E402
from tt_rad_dino._vendor.tt_med_common.vit import to_host  # noqa: E402
from tt_rad_dino.tt.profiles import PROFILES  # noqa: E402
from tt_rad_dino.tt.trace import DEFAULT_TRACE_REGION_SIZE, TracedEncoder  # noqa: E402

pytestmark = pytest.mark.device

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
BLOCKS = int(os.environ.get("RAD_DINO_TRACE_BLOCKS", str(NUM_LAYERS)))
PROFILE = os.environ.get("RAD_DINO_TRACE_PROFILE", "fast")


def pixels(name: str) -> torch.Tensor:
    return torch.from_numpy(preprocess(SAMPLES / f"{name}.jpeg"))[None].float()


def test_traced_equals_untraced_bitwise():
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"):
        pytest.fail("trace capture needs fast dispatch: unset TT_METAL_SLOW_DISPATCH_MODE")
    px = {k: pixels(k) for k in ("cxr_normal", "cxr_pneumonia")}
    wall: dict[str, float] = {}
    with open_p150(trace_region_size=DEFAULT_TRACE_REGION_SIZE) as dev:
        model = TtRadDino(dev, load_reference(path=weights_path()), PROFILES[PROFILE])
        eager = {}
        for k, p in px.items():
            t0 = time.perf_counter()
            if BLOCKS == NUM_LAYERS:
                eager[k] = model.forward(p)["final_norm"]
            else:
                if model.pixel_embed is None:
                    cols = ttnn.from_torch(im2col(p), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                else:  # RAD_DINO_PATCH_EMBED=device (prototype): ROW_MAJOR pixels
                    cols = model.pixel_embed.upload(p)
                y = model.encode_cols(cols, blocks=BLOCKS)
                eager[k] = to_host(y)
                ttnn.deallocate(y)
                ttnn.deallocate(cols)
            wall[f"eager_{k}"] = time.perf_counter() - t0
        enc = TracedEncoder(model, blocks=BLOCKS)
        try:
            t0 = time.perf_counter()
            enc.capture(model.trace_input(px["cxr_normal"]))
            wall["capture"] = time.perf_counter() - t0
            traced = {}
            for k, p in px.items():
                t0 = time.perf_counter()
                traced[k] = enc.run_cols(model.trace_input(p))
                wall[f"traced_{k}"] = time.perf_counter() - t0
        finally:
            enc.close()
        grid = dev.compute_with_storage_grid_size()
    equal = {k: bool(torch.equal(traced[k], eager[k])) for k in px}
    cross = bool(torch.equal(traced["cxr_pneumonia"], eager["cxr_normal"]))
    res = {"blocks": BLOCKS, "profile": PROFILE, "patch_embed": model.patch_embed, "dispatch": resolve_dispatch(),
           "grid": f"{grid.x}x{grid.y}",
           "simulator": bool(os.environ.get("TT_METAL_SIMULATOR")), "num_command_queues": 1,
           "shape": list(traced["cxr_normal"].shape), "bitwise_equal": equal,
           "max_abs_diff": {k: float((traced[k] - eager[k]).abs().max()) for k in px},
           "negative_control": {"traced_pneumonia_equals_eager_normal": cross,
                                "max_abs_diff": float((traced["cxr_pneumonia"] - eager["cxr_normal"]).abs().max())},
           "wall_s": {k: round(v, 3) for k, v in wall.items()},
           "wall_label": "sim (not hardware latency)" if os.environ.get("TT_METAL_SIMULATOR") else "measured"}
    if os.environ.get("RAD_DINO_TRACE_OUT"):
        Path(os.environ["RAD_DINO_TRACE_OUT"]).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res))
    assert traced["cxr_normal"].shape == (1, 1370, 768)
    assert not cross, "negative control: the traced output must follow the new input"
    assert equal == {"cxr_normal": True, "cxr_pneumonia": True}, res["max_abs_diff"]
