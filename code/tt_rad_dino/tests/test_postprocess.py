import pytest
import torch

from tt_rad_dino.host.postprocess import GRID, patch_grid, split_tokens


def test_split_tokens_takes_cls_first():
    tokens = torch.arange(2 * (1 + GRID * GRID) * 4, dtype=torch.float32).reshape(2, 1 + GRID * GRID, 4)
    cls, patch = split_tokens(tokens)
    assert torch.equal(cls, tokens[:, 0]) and torch.equal(patch, tokens[:, 1:])


def test_patch_grid_is_row_major_like_upstream_rearrange():
    patch = torch.randn(1, GRID * GRID, 5)
    grid = patch_grid(patch)
    assert grid.shape == (1, 5, GRID, GRID)
    row, col = 3, 11
    assert torch.equal(grid[0, :, row, col], patch[0, row * GRID + col])


def test_wrong_token_counts_are_rejected():
    with pytest.raises(ValueError):
        split_tokens(torch.zeros(1, GRID * GRID, 4))
    with pytest.raises(ValueError):
        patch_grid(torch.zeros(1, GRID * GRID + 1, 4))

