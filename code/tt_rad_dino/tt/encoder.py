"""The `tt` backend: pixels (B, 3, 518, 518) fp32 -> (cls (B, 768), patch (B, 1369, 768)) fp32, one image at a time."""

from __future__ import annotations

import atexit
from pathlib import Path

import torch

from tt_rad_dino.host.postprocess import split_tokens
from tt_rad_dino.reference.rad_dino import load_reference
from tt_rad_dino.tt.device import open_p150, resolve_dispatch, weights_path
from tt_rad_dino.tt.model import TtRadDino
from tt_rad_dino.tt.profiles import PROFILES


class TtEncoder:
    """Opens the device, uploads one profile's weights, and encodes images until `close()`."""

    def __init__(self, profile: str = "accurate", device_id: int = 0, weights: Path | str | None = None):
        self.profile = PROFILES[profile]
        self.dispatch = resolve_dispatch()
        self._ctx = open_p150(device_id, self.dispatch)
        self.device = self._ctx.__enter__()
        try:
            self.model = TtRadDino(self.device, load_reference(path=weights or weights_path()), self.profile)
        except BaseException:
            self.close()
            raise

    @torch.inference_mode()
    def __call__(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        toks = torch.cat([self.model.forward(pixels[i : i + 1])["final_norm"] for i in range(pixels.shape[0])])
        return split_tokens(toks)

    def close(self) -> None:
        ctx, self._ctx = self._ctx, None
        if ctx is not None:
            ctx.__exit__(None, None, None)


def make_encoder(profile: str = "accurate") -> TtEncoder:
    enc = TtEncoder(profile)
    atexit.register(enc.close)
    return enc
