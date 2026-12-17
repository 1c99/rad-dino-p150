"""PROTOTYPE, not run on a p150 yet: the patchify of the patch embed on the device, behind RAD_DINO_PATCH_EMBED=device
(the default, `host`, is the host im2col of `tt_rad_dino.tt.weights`). docs/DEVICE_PATCH_EMBED_TEST.md has the card
A/B that decides whether it stays.

The host path builds the (B, 1370, 608) patch rows on the CPU and uploads them in TILE layout, so the host also
tilizes them. Here the host only reorders the pixels to NHWC with the channels padded 3 -> 4 and uploads them in
ROW_MAJOR layout (no host tilize); the device then
  1. views each image row as 37 groups of 14 pixels x 4 channels: (B, 518, 37, 56);
  2. `ttnn.fold(stride_h=14, stride_w=1)` stacks 14 such rows per patch: one row of K = 14 * 14 * 4 = 784 values per
     patch, in (kh, kw, c) order;
  3. pads K to 800 (a tile multiple) with zeros and puts one zero row in front (the CLS slot);
  4. tilizes and runs the same `ViTBlock.embed` as the host path: one matmul and the same additive table
     (`tt_med_common.vit_weights.embed_table`; the zero row gives CLS + its position).
The weight is the conv weight with the channel padded to 4, in (kh, kw, c) row order, padded to 800 rows with zeros
(`device_patch_weight`), so the padded channel and the padded K add exact zeros.

The fold-then-linear patch embedding with NHWC input and channels padded to 4 follows tt-metal's ViT demo,
models/demos/vision/classification/vit/common/tt/ttnn_optimized_interleaved_vit.py `vit_patch_embeddings`
(Apache-2.0). Its K order differs from the host path's (c, kh, kw), so the matmul sums in another order and the
result is not bit-identical to the host path; the frozen gates decide.

Upload size grows from 1370 x 608 to 518 x 518 x 4 values (+29 %); any gain has to come from dropping the host
gather and tilize. Not run: whether ttnn.fold, ttnn.pad and ttnn.concat at these shapes compile on a p150 at the
pinned tt-metal, and the speed.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tt_rad_dino._vendor.tt_med_common import vit_weights as vw
from tt_rad_dino.reference.rad_dino import GRID, PATCH_SIZE

C_PAD = 4
K_DEV = PATCH_SIZE * PATCH_SIZE * C_PAD  # 784
K_DEV_PAD = vw.tile_ceil(K_DEV)  # 800


def host_pixel_layout(pixels: torch.Tensor) -> torch.Tensor:
    """(B, 3, 518, 518) -> (B, 518, 37, 56) fp32: NHWC, channels zero-padded to 4, each row seen as 37 patch-wide
    groups of 14 pixels x 4 channels. A view of one contiguous NHWC copy; this is what goes to the device."""
    b, c, h, w = pixels.shape
    nhwc = F.pad(pixels.float().permute(0, 2, 3, 1), (0, C_PAD - c))
    return nhwc.contiguous().reshape(b, h, w // PATCH_SIZE, PATCH_SIZE * C_PAD)


def device_patch_weight(conv_weight: torch.Tensor) -> torch.Tensor:
    """Conv2d weight (D, 3, 14, 14) -> (800, D) fp32 in the fold's (kh, kw, c) row order, c padded to 4, rows past
    784 zero."""
    d, c = conv_weight.shape[:2]
    w = F.pad(conv_weight.detach().float(), (0, 0, 0, 0, 0, C_PAD - c)).permute(2, 3, 1, 0).reshape(K_DEV, d)
    out = torch.zeros(K_DEV_PAD, d)
    out[:K_DEV] = w
    return out


class DevicePatchEmbed:
    """Device patchify + the shared embed matmul and table. `upload` puts host pixels on the device (ROW_MAJOR);
    `__call__` maps that buffer to the (B, 1370, 768) token tensor and leaves the buffer allocated (trace input)."""

    def __init__(self, device, vit, weight, table, ttnn_mod=None):
        import importlib

        self.tt = ttnn_mod or importlib.import_module("ttnn")
        self.device, self.vit, self.w, self.table = device, vit, weight, table
        self._cls_slot: dict[int, object] = {}

    def host(self, pixels: torch.Tensor):
        """Host-side ttnn tensor (not on the device) of the pixel layout, for copy_host_to_device_tensor."""
        tt = self.tt
        return tt.from_torch(host_pixel_layout(pixels), dtype=tt.bfloat16, layout=tt.ROW_MAJOR_LAYOUT)

    def upload(self, pixels: torch.Tensor):
        tt = self.tt
        return tt.from_torch(host_pixel_layout(pixels), dtype=tt.bfloat16, layout=tt.ROW_MAJOR_LAYOUT,
                             device=self.device)

    def cls_slot(self, b: int):
        """The zero row in front of the patch rows, one per batch size, kept for the life of the model."""
        if b not in self._cls_slot:
            tt = self.tt
            self._cls_slot[b] = tt.from_torch(torch.zeros(b, 1, K_DEV_PAD), dtype=tt.bfloat16,
                                              layout=tt.ROW_MAJOR_LAYOUT, device=self.device)
        return self._cls_slot[b]

    def __call__(self, px):
        tt = self.tt
        b = px.shape[0]
        folded = tt.fold(px, PATCH_SIZE, 1, collapse_output=True)  # (B * 1369, 784), rows in (gy, gx) order
        rows = tt.reshape(folded, (b, GRID * GRID, K_DEV))
        padded = tt.pad(rows, padding=((0, 0), (0, 0), (0, K_DEV_PAD - K_DEV)), value=0.0)
        tt.deallocate(folded)
        cols_rm = tt.concat([self.cls_slot(b), padded], dim=1)  # (B, 1370, 800)
        tt.deallocate(padded)
        cols = tt.to_layout(cols_rm, tt.TILE_LAYOUT)
        tt.deallocate(cols_rm)
        out = self.vit.embed(cols, self.w, self.table)
        tt.deallocate(cols)
        return out

    def close(self) -> None:
        for t in self._cls_slot.values():
            self.tt.deallocate(t)
        self._cls_slot.clear()
