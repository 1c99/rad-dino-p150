"""Pure-PyTorch fp32 reference of RAD-DINO (microsoft/rad-dino, DINOv2 ViT-B/14 at 518x518).

The module tree mirrors the TTNN port one to one (patch embed, 12 pre-norm blocks, final LayerNorm), so every
stage the TT path produces has a golden here. Weights are read straight from the pinned upstream safetensors;
`tests/test_reference.py` proves this module matches upstream `transformers.Dinov2Model`."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

WEIGHTS_REPO = "microsoft/rad-dino"
WEIGHTS_REVISION = "110cbc18d5133582e320b43d53bf5c44e410c936"
WEIGHTS_FILENAME = "model.safetensors"

IMAGE_SIZE = 518
PATCH_SIZE = 14
GRID = IMAGE_SIZE // PATCH_SIZE
NUM_PATCHES = GRID * GRID
EMBED_DIM = 768
NUM_HEADS = 12
NUM_LAYERS = 12
MLP_DIM = 3072
LN_EPS = 1e-6


class Encoded(NamedTuple):
    cls: torch.Tensor
    patch: torch.Tensor
    stages: dict[str, torch.Tensor]


def _bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Batched matmul with fp32 accumulation for bf16 operands.

    Products of two bf16 values are exact in fp32, so this equals a bf16 GEMM that accumulates in fp32 and rounds
    its output to bf16 (the TTNN fp32-dest-acc contract). It exists because torch's CPU bf16 bmm is ~100x slower
    than fp32 on this host. fp32 operands take the plain path, so the golden is unaffected."""
    if a.dtype == torch.bfloat16:
        return (a.float() @ b.float()).to(torch.bfloat16)
    return a @ b


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head_dim = EMBED_DIM // NUM_HEADS
        self.query = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.key = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.value = nn.Linear(EMBED_DIM, EMBED_DIM)
        self.dense = nn.Linear(EMBED_DIM, EMBED_DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = (proj(x).view(b, n, NUM_HEADS, self.head_dim).transpose(1, 2) for proj in (self.query, self.key, self.value))
        attn = torch.softmax(_bmm(q, k.transpose(-2, -1)) * self.head_dim**-0.5, dim=-1)
        return self.dense(_bmm(attn, v).transpose(1, 2).reshape(b, n, EMBED_DIM))


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(EMBED_DIM, eps=LN_EPS)
        self.attention = _Attention()
        self.lambda1 = nn.Parameter(torch.ones(EMBED_DIM))
        self.norm2 = nn.LayerNorm(EMBED_DIM, eps=LN_EPS)
        self.fc1 = nn.Linear(EMBED_DIM, MLP_DIM)
        self.fc2 = nn.Linear(MLP_DIM, EMBED_DIM)
        self.lambda2 = nn.Parameter(torch.ones(EMBED_DIM))

    def forward(self, x: torch.Tensor, prefix: str, stages: dict[str, torch.Tensor] | None) -> torch.Tensor:
        attn = self.attention(self.norm1(x)) * self.lambda1
        x = x + attn
        mlp = self.fc2(F.gelu(self.fc1(self.norm2(x)))) * self.lambda2
        x = x + mlp
        if stages is not None:
            stages[f"{prefix}.attn"] = attn
            stages[f"{prefix}.mlp"] = mlp
            stages[prefix] = x
        return x


class RadDinoReference(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, EMBED_DIM, kernel_size=PATCH_SIZE, stride=PATCH_SIZE)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, EMBED_DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, NUM_PATCHES + 1, EMBED_DIM))
        self.blocks = nn.ModuleList(_Block() for _ in range(NUM_LAYERS))
        self.norm = nn.LayerNorm(EMBED_DIM, eps=LN_EPS)

    def forward(self, pixel_values: torch.Tensor, capture: bool = False) -> Encoded:
        if pixel_values.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"expected (B, 3, {IMAGE_SIZE}, {IMAGE_SIZE}), got {tuple(pixel_values.shape)}")
        stages: dict[str, torch.Tensor] | None = {"input": pixel_values} if capture else None
        x = self.patch_embed(pixel_values).flatten(2).transpose(1, 2)
        if stages is not None:
            stages["patch_embed"] = x
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1) + self.pos_embed
        if stages is not None:
            stages["embeddings"] = x
        for i, block in enumerate(self.blocks):
            x = block(x, f"block{i:02d}", stages)
        x = self.norm(x)
        cls, patch = x[:, 0], x[:, 1:]
        if stages is not None:
            stages["final_norm"] = x
        return Encoded(cls=cls, patch=patch, stages=stages or {})


def _upstream_key(name: str) -> str:
    """Map a RadDinoReference parameter name to its key in the upstream checkpoint."""
    fixed = {
        "patch_embed.weight": "embeddings.patch_embeddings.projection.weight",
        "patch_embed.bias": "embeddings.patch_embeddings.projection.bias",
        "cls_token": "embeddings.cls_token",
        "pos_embed": "embeddings.position_embeddings",
        "norm.weight": "layernorm.weight",
        "norm.bias": "layernorm.bias",
    }
    if name in fixed:
        return fixed[name]
    _, idx, rest = name.split(".", 2)
    block = {
        "attention.query": "attention.attention.query",
        "attention.key": "attention.attention.key",
        "attention.value": "attention.attention.value",
        "attention.dense": "attention.output.dense",
        "fc1": "mlp.fc1",
        "fc2": "mlp.fc2",
        "norm1": "norm1",
        "norm2": "norm2",
    }
    if rest in ("lambda1", "lambda2"):
        return f"encoder.layer.{idx}.layer_scale{rest[-1]}.lambda1"
    module, leaf = rest.rsplit(".", 1)
    return f"encoder.layer.{idx}.{block[module]}.{leaf}"


def weights_path(revision: str = WEIGHTS_REVISION) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(WEIGHTS_REPO, WEIGHTS_FILENAME, revision=revision))


def load_reference(dtype: torch.dtype = torch.float32, path: Path | None = None) -> RadDinoReference:
    """Build the reference on CPU with every parameter taken from the pinned checkpoint.

    Fails if any port parameter has no upstream tensor, or any upstream tensor other than the pre-training
    mask token is left unused, so a silent partial load cannot happen."""
    state = load_file(str(path or weights_path()))
    model = RadDinoReference()
    mapped = {name: state[_upstream_key(name)] for name, _ in model.named_parameters()}
    unused = set(state) - {_upstream_key(n) for n in mapped} - {"embeddings.mask_token"}
    if unused:
        raise KeyError(f"upstream tensors not consumed by the reference: {sorted(unused)}")
    model.load_state_dict(mapped, strict=True)
    return model.eval().to(dtype)
