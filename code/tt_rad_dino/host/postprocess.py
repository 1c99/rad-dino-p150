"""Host post-processing: the encoder's final-norm tokens to the upstream `RadDino.extract_features` outputs."""

from __future__ import annotations

import torch

GRID = 37


def split_tokens(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 1 + 37*37, C) final-norm tokens to (cls (B, C), patch (B, 37*37, C))."""
    if tokens.shape[1] != 1 + GRID * GRID:
        raise ValueError(f"expected {1 + GRID * GRID} tokens, got {tokens.shape[1]}")
    return tokens[:, 0], tokens[:, 1:]


def patch_grid(patch: torch.Tensor) -> torch.Tensor:
    """(B, 37*37, C) row-major patch tokens to (B, C, 37, 37), as upstream `reshape_patch_tokens`."""
    b, n, c = patch.shape
    if n != GRID * GRID:
        raise ValueError(f"expected {GRID * GRID} patch tokens, got {n}")
    return patch.transpose(1, 2).reshape(b, c, GRID, GRID)

