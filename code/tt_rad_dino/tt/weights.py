"""Host-side (no ttnn) layout of RAD-DINO's weights and input for the device graph.

The math is `tt_med_common.vit_weights` (vendored under `tt_rad_dino._vendor`): patch rows for a one-matmul patch
embed, an additive table that holds CLS + its position, the patch positions and the conv bias, and LayerScale folded
into proj and fc2 in fp32. This module only maps `RadDinoReference`'s attribute names onto it.
"""

from __future__ import annotations

import torch

from tt_rad_dino._vendor.tt_med_common import vit_weights as vw
from tt_rad_dino.reference.rad_dino import GRID, PATCH_SIZE, RadDinoReference

TOKENS = GRID * GRID + 1
PATCH_K = 3 * PATCH_SIZE * PATCH_SIZE
PATCH_K_PAD = vw.tile_ceil(PATCH_K)  # 608; the extra columns are zero in both operands


def im2col(pixels: torch.Tensor) -> torch.Tensor:
    """(B, 3, 518, 518) -> (B, 1370, 608) fp32: row 0 zero (the CLS slot), rows 1.. the 14x14x3 patches in conv order."""
    return vw.patch_columns(pixels, PATCH_SIZE, prefix=1)


def embed_tables(ref: RadDinoReference) -> tuple[torch.Tensor, torch.Tensor]:
    """Patch-embed weight (608, 768) and the additive table (1370, 768): CLS + pos[0] for row 0, pos + conv bias after."""
    pos = ref.pos_embed[0]
    table = vw.embed_table(pos[1:], ref.patch_embed.bias, ref.cls_token[0], prefix_pos=pos[:1])
    return vw.patch_embed_weight(ref.patch_embed.weight), table


def _pair(m) -> tuple[torch.Tensor, torch.Tensor]:
    return m.weight, m.bias


def block_tensors(blk) -> dict[str, torch.Tensor]:
    """fp32 host weights of one block in ttnn.linear layout (in, out), LayerScale folded into proj and fc2."""
    a = blk.attention
    return vw.block_tensors(norm1=_pair(blk.norm1), qkv=vw.fuse_qkv(_pair(a.query), _pair(a.key), _pair(a.value)),
                            proj=_pair(a.dense), ls1=blk.lambda1, norm2=_pair(blk.norm2), fc1=_pair(blk.fc1),
                            fc2=_pair(blk.fc2), ls2=blk.lambda2)
