"""The device graph's dtypes on the host: TtRadDino built and run (`encode_cols`, the trace body) on a stand-in ttnn
that keeps only each tensor's dtype and shape, with the real ops' dtype rule (an op returns its `dtype` argument if
given, else its input's dtype; layer_norm always returns its input's dtype). Pins the precision choices that are not
Profile fields (tt/profiles.py)."""

from __future__ import annotations

import importlib
import sys
import types

import pytest
import torch

from tt_rad_dino.tt.profiles import PROFILES


class Tensor:
    def __init__(self, dtype: str, shape):
        self.dtype, self.shape = dtype, tuple(shape)


class Device:
    def compute_with_storage_grid_size(self):
        return types.SimpleNamespace(x=11, y=10)


def stand_in(ops: list) -> types.ModuleType:
    tt = types.ModuleType("ttnn")
    tt.bfloat16, tt.float32, tt.bfloat8_b = "bfloat16", "float32", "bfloat8_b"
    tt.TILE_LAYOUT, tt.ROW_MAJOR_LAYOUT = "tile", "row_major"
    tt.MathFidelity = types.SimpleNamespace(HiFi2="HiFi2", HiFi3="HiFi3", HiFi4="HiFi4")
    tt.WormholeComputeKernelConfig = tt.SDPAProgramConfig = lambda **kw: kw

    def op(name, out, *inputs):
        ops.append((name, tuple(i.dtype for i in inputs), out.dtype))
        return out

    tt.from_torch = lambda t, dtype, layout, device=None: Tensor(dtype, t.shape)
    tt.deallocate = lambda t: None
    tt.typecast = lambda x, dtype: op("typecast", Tensor(dtype, x.shape), x)
    tt.gelu = lambda x: op("gelu", Tensor(x.dtype, x.shape), x)
    tt.add = lambda a, b, dtype=None: op("add", Tensor(dtype or a.dtype, a.shape), a, b)
    tt.linear = lambda x, w, bias=None, compute_kernel_config=None, dtype=None: op(
        "linear", Tensor(dtype or x.dtype, (*x.shape[:-1], w.shape[-1])), x, w)
    tt.layer_norm = lambda x, weight, bias, epsilon, compute_kernel_config: op(
        "layer_norm", Tensor(x.dtype, x.shape), x, weight, bias)

    def split_heads(qkv, num_heads, transpose_key):
        b, n, d3 = qkv.shape
        return tuple(Tensor(qkv.dtype, (b, num_heads, n, d3 // 3 // num_heads)) for _ in range(3))

    def sdpa(q, k, v, is_causal, scale, program_config, compute_kernel_config):
        return op("sdpa", Tensor(q.dtype, q.shape), q, k, v)

    def concatenate_heads(x):
        b, h, n, d = x.shape
        return Tensor(x.dtype, (b, 1, n, h * d))

    tt.transformer = types.SimpleNamespace(split_query_key_value_and_split_heads=split_heads,
                                           scaled_dot_product_attention=sdpa, concatenate_heads=concatenate_heads)
    return tt


@pytest.fixture
def model_module(monkeypatch):
    ops: list = []
    monkeypatch.setitem(sys.modules, "ttnn", stand_in(ops))
    monkeypatch.delenv("RAD_DINO_PATCH_EMBED", raising=False)
    name = "tt_rad_dino.tt.model"
    prior = sys.modules.pop(name, None)
    try:
        yield importlib.import_module(name), ops
    finally:
        sys.modules.pop(name, None)
        if prior is not None:
            sys.modules[name] = prior


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_final_layernorm_runs_in_fp32(model_module, reference, profile):
    """CLS[38], which the shipped probe weights 838 times the median channel, is the final LayerNorm's bias minus a
    small term: a bf16 bias or a bf16 output moves the probe logit by up to 0.1 (profiles.py)."""
    mod, ops = model_module
    model = mod.TtRadDino(Device(), reference, PROFILES[profile])
    assert (model.norm_w.dtype, model.norm_b.dtype) == ("float32", "float32")
    out = model.encode_cols(Tensor("bfloat16", (1, mod.TOKENS, 608)))
    assert ops[-1] == ("layer_norm", ("float32", "float32", "float32"), "float32")
    assert out.dtype == "float32"
    tokens = model.upload_tokens(torch.zeros(1, mod.TOKENS, 768))
    assert model.final_norm(tokens).dtype == "float32", "the isolated stage path gets the same final LayerNorm"


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_residual_stream_is_fp32(model_module, reference, profile):
    """bf16 rounding at every residual add was the largest CLS error term of the bf16 graph (profiles.py)."""
    mod, ops = model_module
    model = mod.TtRadDino(Device(), reference, PROFILES[profile])
    model.encode_cols(Tensor("bfloat16", (1, mod.TOKENS, 608)))
    adds = [o for o in ops if o[0] == "add"]
    assert len(adds) == 1 + 2 * 12
    assert all(o[2] == "float32" for o in adds), "the embedding and every residual add keep fp32"
    norms = [o for o in ops if o[0] == "layer_norm"]
    assert len(norms) == 2 * 12 + 1
    assert all(o[1][0] == "float32" for o in norms), "every LayerNorm reads the fp32 residual"
    tokens = model.upload_tokens(torch.zeros(1, mod.TOKENS, 768))
    assert tokens.dtype == "float32", "the stage tests feed blocks the residual dtype"


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_matmul_inputs_and_block_weights_stay_as_profiled(model_module, reference, profile):
    mod, ops = model_module
    p = PROFILES[profile]
    model = mod.TtRadDino(Device(), reference, p)
    model.encode_cols(Tensor("bfloat16", (1, mod.TOKENS, 608)))
    linears = [o for o in ops if o[0] == "linear"]
    assert len(linears) == 1 + 4 * 12
    assert all(o[1][0] == "bfloat16" for o in linears), "every matmul reads bf16 activations"
    for blk in model.blocks:
        for k, t in blk.items():
            assert t.dtype == (p.dtype_of(k) if k in mod.MATMUL_WEIGHTS else "bfloat16"), k
    assert model.embed_w.dtype == p.embed_weight_dtype
