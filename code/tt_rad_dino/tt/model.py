"""RAD-DINO encoder in TTNN: device patch embed, 12 DINOv2 blocks, final LayerNorm, on one Blackhole p150.

Sequence handling: the token tensor keeps logical length 1370 (tile-padded to 1376) from the first upload to the
last readback. SDPA reads the K logical length and fills the 6 padded key columns with -inf itself
(sdpa_program_factory.cpp, `use_padded_mask`), so no attention mask tensor is built. `tests/test_pcc_device.py`
proves the padding stays inert by poisoning the pad rows.

Reused from tt-metal v0.81.0-rc1 (Apache-2.0):
  models/experimental/depth_anything_v2/tt/model_def.py `vit_layer`: LN -> fused QKV linear ->
    split_query_key_value_and_split_heads(transpose_key=False) -> SDPA -> concatenate_heads -> proj, explicit GELU.
Reused from the Depth Anything 3 p150 package (Apache-2.0) `ttnn_da3_metric.py`: logical-1370 upload with no host pad,
  LayerScale folded into proj / fc2 in fp32 before one rounding, patch embed as one matmul on an im2col with
  CLS / pos / conv bias folded into a constant table (`fused_host.patch_embed_tables`).
"""

from __future__ import annotations

import torch

import ttnn

from tt_rad_dino.reference.rad_dino import EMBED_DIM, GRID, LN_EPS, NUM_HEADS, NUM_LAYERS, PATCH_SIZE, RadDinoReference
from tt_rad_dino.tt.profiles import Kernel, Profile

TOKENS = GRID * GRID + 1
PATCH_K = 3 * PATCH_SIZE * PATCH_SIZE
PATCH_K_PAD = 608  # 588 rounded up to a tile multiple; the extra columns are zero in both operands


def kernel_config(k: Kernel | None):
    if k is None:
        return None
    return ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, k.fidelity), math_approx_mode=k.approx,
                                            fp32_dest_acc_en=k.fp32_acc, packer_l1_acc=True)


def im2col(pixels: torch.Tensor) -> torch.Tensor:
    """(1, 3, 518, 518) -> (1, 1370, 608) fp32: row 0 zero (the CLS slot), rows 1.. the 14x14x3 patches in conv-weight order."""
    b = pixels.shape[0]
    p = pixels.reshape(b, 3, GRID, PATCH_SIZE, GRID, PATCH_SIZE).permute(0, 2, 4, 1, 3, 5).reshape(b, GRID * GRID, PATCH_K)
    out = torch.zeros(b, TOKENS, PATCH_K_PAD, dtype=torch.float32)
    out[:, 1:, :PATCH_K] = p
    return out


def embed_tables(ref: RadDinoReference) -> tuple[torch.Tensor, torch.Tensor]:
    """Patch-embed weight (608, 768) and the additive table (1370, 768): CLS + pos[0] for row 0, pos + conv bias after."""
    w = torch.zeros(PATCH_K_PAD, EMBED_DIM)
    w[:PATCH_K] = ref.patch_embed.weight.detach().float().reshape(EMBED_DIM, PATCH_K).T
    table = ref.pos_embed.detach().float()[0].clone()
    table[0] += ref.cls_token.detach().float()[0, 0]
    table[1:] += ref.patch_embed.bias.detach().float()
    return w, table


def block_tensors(blk) -> dict[str, torch.Tensor]:
    """fp32 host weights of one block in ttnn.linear layout (in, out), LayerScale folded into proj and fc2."""
    a = blk.attention
    l1, l2 = blk.lambda1.detach().float(), blk.lambda2.detach().float()
    f = lambda t: t.detach().float()  # noqa: E731
    return {
        "norm1_w": f(blk.norm1.weight), "norm1_b": f(blk.norm1.bias),
        "qkv_w": torch.cat([f(a.query.weight), f(a.key.weight), f(a.value.weight)]).T.contiguous(),
        "qkv_b": torch.cat([f(a.query.bias), f(a.key.bias), f(a.value.bias)]),
        "proj_w": (f(a.dense.weight).T * l1[None, :]).contiguous(), "proj_b": f(a.dense.bias) * l1,
        "norm2_w": f(blk.norm2.weight), "norm2_b": f(blk.norm2.bias),
        "fc1_w": f(blk.fc1.weight).T.contiguous(), "fc1_b": f(blk.fc1.bias),
        "fc2_w": (f(blk.fc2.weight).T * l2[None, :]).contiguous(), "fc2_b": f(blk.fc2.bias) * l2,
    }


MATMUL_WEIGHTS = ("qkv_w", "proj_w", "fc1_w", "fc2_w")


class TtRadDino:
    """Device-resident weights for one profile; `forward` returns host fp32 stages keyed like the goldens."""

    def __init__(self, device, ref: RadDinoReference, profile: Profile, perturb: float = 0.0):
        self.device, self.profile = device, profile
        self.poison_pad: float | None = None  # test hook: fill the 6 tile-pad rows of qkv with this value
        self.mm = kernel_config(profile.matmul)
        self.ln = kernel_config(profile.layernorm)
        self.sdpa = kernel_config(profile.sdpa)
        gen = torch.Generator().manual_seed(1234)

        def up(t: torch.Tensor, dtype=ttnn.bfloat16, name: str = ""):
            if perturb and name in MATMUL_WEIGHTS:  # negative control: relative Gaussian noise on matmul weights
                t = t + perturb * t.std() * torch.randn(t.shape, generator=gen)
            t = t if t.dim() > 1 else t[None]
            return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)

        w, table = embed_tables(ref)
        self.embed_w = up(w, getattr(ttnn, profile.embed_weight_dtype))
        self.embed_table = up(table[None])
        self.blocks = [{k: up(v, getattr(ttnn, profile.dtype_of(k)) if k in MATMUL_WEIGHTS else ttnn.bfloat16, k)
                        for k, v in block_tensors(b).items()}
                       for b in ref.blocks]
        self.norm_w, self.norm_b = up(ref.norm.weight.detach().float()), up(ref.norm.bias.detach().float())
        grid = device.compute_with_storage_grid_size()
        self.sdpa_pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=128, k_chunk_size=128,
                                              exp_approx_mode=False)

    def upload_tokens(self, x: torch.Tensor):
        return ttnn.from_torch(x.float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)

    def embed(self, pixels: torch.Tensor):
        cols = ttnn.from_torch(im2col(pixels), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.device)
        out = self.embed_cols(cols)
        ttnn.deallocate(cols)
        return out

    def embed_cols(self, cols):
        """Device im2col columns (1, 1370, 608) -> tokens; `cols` stays allocated (the trace input buffer)."""
        x = ttnn.linear(cols, self.embed_w, compute_kernel_config=self.mm, dtype=ttnn.bfloat16)
        out = ttnn.add(x, self.embed_table)
        ttnn.deallocate(x)
        return out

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
        p = self.blocks[i]
        h = ttnn.layer_norm(x, weight=p["norm1_w"], bias=p["norm1_b"], epsilon=LN_EPS, compute_kernel_config=self.ln)
        qkv = ttnn.linear(h, p["qkv_w"], bias=p["qkv_b"], compute_kernel_config=self.mm, dtype=ttnn.bfloat16)
        ttnn.deallocate(h)
        if self.poison_pad is not None:
            qkv = ttnn.fill_implicit_tile_padding(qkv, self.poison_pad)
        q, k, v = ttnn.transformer.split_query_key_value_and_split_heads(qkv, num_heads=NUM_HEADS, transpose_key=False)
        ttnn.deallocate(qkv)
        ctx = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=False, scale=(EMBED_DIM // NUM_HEADS) ** -0.5,
                                                            program_config=self.sdpa_pc, compute_kernel_config=self.sdpa)
        for t in (q, k, v):
            ttnn.deallocate(t)
        ctx = ttnn.transformer.concatenate_heads(ctx)
        attn = ttnn.linear(ctx, p["proj_w"], bias=p["proj_b"], compute_kernel_config=self.mm, dtype=ttnn.bfloat16)
        ttnn.deallocate(ctx)
        x = ttnn.add(x, attn)
        h = ttnn.layer_norm(x, weight=p["norm2_w"], bias=p["norm2_b"], epsilon=LN_EPS, compute_kernel_config=self.ln)
        h1 = ttnn.linear(h, p["fc1_w"], bias=p["fc1_b"], compute_kernel_config=self.mm, dtype=ttnn.bfloat16)
        ttnn.deallocate(h)
        h1 = ttnn.gelu(h1)
        mlp = ttnn.linear(h1, p["fc2_w"], bias=p["fc2_b"], compute_kernel_config=self.mm, dtype=ttnn.bfloat16)
        ttnn.deallocate(h1)
        out = ttnn.add(x, mlp)
        ttnn.deallocate(x)
        if branches is not None:
            branches[f"block{i:02d}.attn"], branches[f"block{i:02d}.mlp"] = to_host(attn), to_host(mlp)
        ttnn.deallocate(attn)
        ttnn.deallocate(mlp)
        return out

    def final_norm(self, x):
        return ttnn.layer_norm(x, weight=self.norm_w, bias=self.norm_b, epsilon=LN_EPS, compute_kernel_config=self.ln)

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


def to_host(t) -> torch.Tensor:
    out = ttnn.to_torch(t).float()
    return out.reshape(1, -1, out.shape[-1])
