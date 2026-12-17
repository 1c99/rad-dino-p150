"""The device patch embed prototype (tt/patch_embed_device.py, RAD_DINO_PATCH_EMBED=device) on the host: its pixel
layout, emulated through ttnn.fold's documented reshape, times its weight gives the same patch embedding as the
default host im2col path; and the default stays `host`."""

import pytest
import torch
import torch.nn.functional as F

from tt_rad_dino.reference.rad_dino import EMBED_DIM, GRID, PATCH_SIZE
from tt_rad_dino.tt.patch_embed_device import K_DEV, K_DEV_PAD, device_patch_weight, host_pixel_layout
from tt_rad_dino.tt.weights import im2col
from tt_rad_dino._vendor.tt_med_common import vit_weights as vw


def emulate_device_cols(px_layout: torch.Tensor) -> torch.Tensor:
    """fold(stride_h=14, stride_w=1, collapse_output=True) -> reshape (B, 1369, 784) -> pad K to 800 -> zero row
    in front: what DevicePatchEmbed feeds the embed matmul, in fp32."""
    b, h, gw, kc = px_layout.shape
    sh = PATCH_SIZE
    folded = px_layout.reshape(b, h // sh, sh, gw, kc).permute(0, 1, 3, 2, 4).reshape(b * (h // sh) * gw, sh * kc)
    rows = F.pad(folded.reshape(b, GRID * GRID, K_DEV), (0, K_DEV_PAD - K_DEV))
    return torch.cat([torch.zeros(b, 1, K_DEV_PAD), rows], dim=1)


def test_layout_shapes():
    px = torch.randn(2, 3, 518, 518)
    assert host_pixel_layout(px).shape == (2, 518, GRID, PATCH_SIZE * 4)
    assert device_patch_weight(torch.randn(EMBED_DIM, 3, 14, 14)).shape == (800, EMBED_DIM)
    assert (K_DEV, K_DEV_PAD) == (784, 800)


def test_device_layout_gives_the_host_path_patch_embedding():
    g = torch.Generator().manual_seed(0)
    px = torch.randn(2, 3, 518, 518, generator=g)
    conv_w = torch.randn(EMBED_DIM, 3, 14, 14, generator=g) * 0.02
    cols = emulate_device_cols(host_pixel_layout(px))
    w = device_patch_weight(conv_w)
    assert not cols[:, 0].any() and not w[K_DEV:].any()
    assert not w[:K_DEV].reshape(14, 14, 4, -1)[:, :, 3].any()  # the padded channel
    want = im2col(px) @ vw.patch_embed_weight(conv_w)
    torch.testing.assert_close(cols @ w, want, rtol=1e-4, atol=1e-4)
    with torch.no_grad():
        conv = F.conv2d(px, conv_w, stride=14).flatten(2).transpose(1, 2)
    torch.testing.assert_close((cols @ w)[:, 1:], conv, rtol=1e-4, atol=1e-4)


def test_patch_embed_mode_defaults_to_host(monkeypatch):
    import importlib
    import sys
    import types

    name = "tt_rad_dino.tt.model"
    monkeypatch.setitem(sys.modules, "ttnn", types.SimpleNamespace(bfloat16="bf16", TILE_LAYOUT="tile"))
    prior = sys.modules.pop(name, None)
    try:
        model = importlib.import_module(name)
        monkeypatch.delenv(model.PATCH_EMBED_ENV, raising=False)
        assert model.patch_embed_mode() == "host"
        monkeypatch.setenv(model.PATCH_EMBED_ENV, "device")
        assert model.patch_embed_mode() == "device"
        assert model.patch_embed_mode("host") == "host"
        with pytest.raises(ValueError, match="expected one of"):
            model.patch_embed_mode("gpu")
    finally:
        sys.modules.pop(name, None)
        if prior is not None:
            sys.modules[name] = prior
