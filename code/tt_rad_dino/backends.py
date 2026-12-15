"""Encoder backends behind one signature, so eval and goldens never branch on where the model runs.

An encoder maps preprocessed float32 pixels (B, 3, 518, 518) to float32 (cls (B, 768), patch (B, 1369, 768)).
The TT path plugs in as one more `BACKENDS` entry whose factory opens the device and returns such a function."""

from __future__ import annotations

from typing import Callable

import torch

from tt_rad_dino.reference.rad_dino import load_reference

Encoder = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def _torch_cpu(dtype: torch.dtype) -> Encoder:
    model = load_reference(dtype)

    @torch.inference_mode()
    def encode(pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = model(pixels.to(dtype))
        return out.cls.float(), out.patch.float()

    return encode


def _tt(profile: str = "accurate") -> Encoder:
    from tt_rad_dino.tt.encoder import make_encoder

    return make_encoder(profile)


BACKENDS: dict[str, Callable[..., Encoder]] = {
    "cpu_fp32": lambda: _torch_cpu(torch.float32),
    "cpu_bf16": lambda: _torch_cpu(torch.bfloat16),
    "tt": _tt,
}


def make_encoder(name: str, **kwargs) -> Encoder:
    return BACKENDS[name](**kwargs)
