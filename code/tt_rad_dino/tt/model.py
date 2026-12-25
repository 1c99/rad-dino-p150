"""RAD-DINO encoder in TTNN: device patch embed, 12 DINOv2 blocks, final LayerNorm, on one Blackhole p150.

The block is the shared `tt_med_common.vit.ViTBlock` (vendored under `tt_rad_dino._vendor`) with SPEC below: GELU MLP,
ttnn.linear matmuls, fp32 residual (tt/profiles.py), SDPA in 128-token chunks. This module keeps RAD-DINO's weight
mapping and forward.

Sequence handling: the token tensor keeps logical length 1370 (tile-padded to 1376) from the first upload to the
last readback. SDPA reads the K logical length and fills the 6 padded key columns with -inf itself
(sdpa_program_factory.cpp, `use_padded_mask`), so no attention mask tensor is built. `tests/test_pcc_device.py`
proves the padding stays inert by poisoning the pad rows.

Embedding: the host lays the image out as patch rows (`tt_rad_dino.tt.weights.im2col`), and the device runs one
matmul plus one add of a constant table that holds CLS, the positions and the conv bias. LayerScale is folded into
proj and fc2 in fp32 before the one rounding on upload. Both come from `tt_med_common.vit_weights`, which explains
the math; `tt_rad_dino.tt.weights` maps RAD-DINO's weights onto it.

The block follows tt-metal v0.81.0-rc1 (Apache-2.0)
  models/experimental/depth_anything_v2/tt/model_def.py `vit_layer`: LN -> fused QKV linear ->
    split_query_key_value_and_split_heads(transpose_key=False) -> SDPA -> concatenate_heads -> proj, explicit GELU.
"""

from __future__ import annotations

import os

import torch

import ttnn

from tt_rad_dino.reference.rad_dino import EMBED_DIM, LN_EPS, NUM_HEADS, NUM_LAYERS, RadDinoReference
from tt_rad_dino._vendor.tt_med_common.vit import Profile, ViTBlock, ViTSpec, to_host
from tt_rad_dino.tt.profiles import RESIDUAL
from tt_rad_dino.tt.weights import TOKENS, block_tensors, embed_tables, im2col

__all__ = ["MATMUL_WEIGHTS", "PATCH_EMBED_ENV", "SPEC", "TOKENS", "TtRadDino", "im2col", "patch_embed_mode", "to_host"]

# Where the patchify runs: "host" (default, im2col on the CPU) or "device" (PROTOTYPE, tt/patch_embed_device.py; not
# run on a p150 yet, docs/DEVICE_PATCH_EMBED_TEST.md).
PATCH_EMBED_ENV = "RAD_DINO_PATCH_EMBED"
PATCH_EMBED_MODES = ("host", "device")


def patch_embed_mode(mode: str | None = None) -> str:
    mode = mode or os.environ.get(PATCH_EMBED_ENV) or "host"
    if mode not in PATCH_EMBED_MODES:
        raise ValueError(f"{PATCH_EMBED_ENV}={mode!r}: expected one of {PATCH_EMBED_MODES}")
    return mode

SPEC = ViTSpec(heads=NUM_HEADS, head_dim=EMBED_DIM // NUM_HEADS, ln_eps=LN_EPS, tokens=TOKENS, residual=RESIDUAL,
               sdpa_chunk=128)

MATMUL_WEIGHTS = ("qkv_w", "proj_w", "fc1_w", "fc2_w")


class TtRadDino:
    """Device-resident weights for one profile; `forward` returns host fp32 stages keyed like the goldens."""

    def __init__(self, device, ref: RadDinoReference, profile: Profile, perturb: float = 0.0,
                 patch_embed: str | None = None):
        self.device, self.profile = device, profile
        self.patch_embed = patch_embed_mode(patch_embed)
        self.poison_pad: float | None = None  # test hook: fill the 6 tile-pad rows of qkv with this value
        self.vit = ViTBlock(device, SPEC, profile)
        gen = torch.Generator().manual_seed(1234)

        def up(t: torch.Tensor, dtype=ttnn.bfloat16, name: str = ""):
            if perturb and name in MATMUL_WEIGHTS:  # negative control: relative Gaussian noise on matmul weights
                t = t + perturb * t.std() * torch.randn(t.shape, generator=gen)
            t = t if t.dim() > 1 else t[None]
            return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

        w, table = embed_tables(ref)
        self.pixel_embed = None
        if self.patch_embed == "device":
            from tt_rad_dino.tt.patch_embed_device import DevicePatchEmbed, device_patch_weight

            w = device_patch_weight(ref.patch_embed.weight)
        self.embed_w = up(w, getattr(ttnn, profile.embed_weight_dtype))
        self.embed_table = up(table[None])
        if self.patch_embed == "device":
            self.pixel_embed = DevicePatchEmbed(device, self.vit, self.embed_w, self.embed_table)
        self.blocks = [{k: up(v, getattr(ttnn, profile.dtype_of(k)) if k in MATMUL_WEIGHTS else ttnn.bfloat16, k)
                        for k, v in block_tensors(b).items()}
                       for b in ref.blocks]
        res = getattr(ttnn, RESIDUAL)
        self.norm_w, self.norm_b = up(ref.norm.weight.detach().float(), res), up(ref.norm.bias.detach().float(), res)

    def upload_tokens(self, x: torch.Tensor):
        return ttnn.from_torch(x.float(), dtype=getattr(ttnn, RESIDUAL), layout=ttnn.TILE_LAYOUT, device=self.device)

    def trace_input(self, pixels: torch.Tensor) -> torch.Tensor:
        """The host tensor the trace input buffer holds: im2col columns (host patch embed) or the pixels (device)."""
        return im2col(pixels) if self.pixel_embed is None else pixels

    def embed(self, pixels: torch.Tensor):
        if self.pixel_embed is None:
            cols = ttnn.from_torch(im2col(pixels), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        else:
            cols = self.pixel_embed.upload(pixels)
        out = self.embed_cols(cols)
        ttnn.deallocate(cols)
        return out

    def embed_cols(self, cols):
        """Device input -> tokens; `cols` stays allocated (the trace input buffer). Host patch embed: im2col columns
        (1, 1370, 608). Device patch embed: the ROW_MAJOR pixel layout of `patch_embed_device.host_pixel_layout`."""
        if self.pixel_embed is not None:
            return self.pixel_embed(cols)
        return self.vit.embed(cols, self.embed_w, self.embed_table)

    def encode_cols(self, cols, blocks: int = NUM_LAYERS):
        """The forward's device ops from device columns to the final LayerNorm, left on device (trace body).
        `blocks` < 12 runs a shorter network, for simulator checks of the trace at full token shape."""
        x = self.embed_cols(cols)
        for i in range(NUM_LAYERS if blocks is None else blocks):
            y = self.block(i, x)
            ttnn.deallocate(x)
            x = y
        y = self.final_norm(x)
        ttnn.deallocate(x)
        return y

    def block(self, i: int, x, branches: dict | None = None):
        return self.vit(self.blocks[i], x, poison_pad=self.poison_pad, branches=branches, name=f"block{i:02d}")

    def final_norm(self, x):
        return self.vit.final_norm(x, self.norm_w, self.norm_b)

    def forward(self, pixels: torch.Tensor, capture: bool = False) -> dict[str, torch.Tensor]:
        """Chained forward of one image (1, 3, 518, 518). capture=True reads back every stage (sim diagnostics)."""
        stages: dict[str, torch.Tensor] = {}
        x = self.embed(pixels)
        if capture:
            stages["embeddings"] = to_host(x)
        for i in range(NUM_LAYERS):
            y = self.block(i, x, stages if capture else None)
            ttnn.deallocate(x)
            x = y
            if capture:
                stages[f"block{i:02d}"] = to_host(x)
        y = self.final_norm(x)
        ttnn.deallocate(x)
        stages["final_norm"] = to_host(y)
        ttnn.deallocate(y)
        return stages

