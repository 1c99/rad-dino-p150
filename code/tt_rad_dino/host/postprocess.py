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


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine similarity over the last dim, computed in float64."""
    return torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=-1)


def pcc(golden: torch.Tensor, actual: torch.Tensor) -> float:
    """Pearson correlation of the flattened tensors in float64 (the quantity ttnn.comparison.comp_pcc reports).
    NaN for a constant or non-finite input; the gates (tt_rad_dino.gates.passes) count NaN as a failure."""
    g, a = golden.double().flatten(), actual.double().flatten()
    g, a = g - g.mean(), a - a.mean()
    return float((g @ a) / (g.norm() * a.norm()))
