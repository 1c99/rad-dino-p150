"""Precision profiles for the TTNN encoder, one table with the `fast` and `accurate` rows.

Every precision choice the device graph makes is a column here; `model.py` reads only this table.
Strings rather than ttnn enums so the table imports (and documents itself) on a host without ttnn.

  accurate  bf16 weights, every matmul / LayerNorm / SDPA at HiFi4 with fp32 dest accumulation.
  fast      bfloat8_b matmul weights, matmuls at HiFi3 and SDPA at HiFi2, both with fp32 accumulation; LayerNorm
            stays HiFi4 + fp32 acc (cheap, and the late-block residual reaches |x| ~ 1e2).

Why fast's SDPA is not the op default (measured on ttsim, eval/sim/variants.fast.*.json, isolated block03, the
weakest block): with sdpa=None (op default) the attention branch PCC is 0.99424 and chained final_norm fails its
gate (0.998911 < 0.9995, eval/sim/fast.cxr_normal.chained.json before this change). Changing one field at a time:
sdpa HiFi2+fp32acc -> 0.99988, HiFi4+fp32acc -> 0.99990, bf16 weights -> 0.99387, HiFi4 matmuls -> 0.99464.
The SDPA accumulator is the error source of the isolated block, not the weights or the matmul fidelity.

Why fast's matmuls are HiFi3, not HiFi2 (measured, chained cxr_normal, eval/sim/variants.fast.chained_*.json):
with SDPA fixed, HiFi2 matmuls still fail final_norm (0.999106). bf16 weights at HiFi2: 0.999179 (fails).
HiFi2 with DA3's weight debias 0.002: 0.999128 (fails; the knob was removed after this run). bf8 weights at HiFi4: 0.999808, at HiFi3: 0.999803 (pass).
Isolated blocks do not show this (ln_pcc >= 0.99997 for every variant): HiFi2's error compounds over 12 blocks.

Known artifact of fast (not fixed): model.block_tensors folds LayerScale (lambda1 / lambda2, whose max/min ratio is
22 to 7e4 per tensor) into the proj_w / fc2_w output columns before the bfloat8_b upload. bfloat8_b shares one
exponent per 16 values of a tile row, here 16 adjacent output columns, so a column scaled far below its neighbours
loses its mantissa. A host emulation on the pinned weights flushes 36 to 47 of the 18,432 folded columns to zero
(the two counts are the 7- and 6-binade cut-offs; the pinned bfp8 rounding code was not checked). The HiFi3 choice
above was measured with this artifact present and every gate passes with it. The untested fix is
weight_dtype_overrides=(("proj_w", "bfloat16"), ("fc2_w", "bfloat16")), then re-check whether HiFi3 is still needed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Kernel:
    fidelity: str
    fp32_acc: bool
    approx: bool = False


HIFI4_FP32 = Kernel("HiFi4", True)
HIFI3_FP32 = Kernel("HiFi3", True)
HIFI2_FP32 = Kernel("HiFi2", True)


@dataclass(frozen=True)
class Profile:
    name: str
    weight_dtype: str
    matmul: Kernel
    layernorm: Kernel
    sdpa: Kernel | None  # None = the op's own default config
    embed_weight_dtype: str = "bfloat16"
    weight_dtype_overrides: tuple[tuple[str, str], ...] = ()  # (matmul weight name, dtype) pairs that differ

    def dtype_of(self, weight: str) -> str:
        return dict(self.weight_dtype_overrides).get(weight, self.weight_dtype)


PROFILES: dict[str, Profile] = {
    "accurate": Profile("accurate", weight_dtype="bfloat16", matmul=HIFI4_FP32, layernorm=HIFI4_FP32, sdpa=HIFI4_FP32),
    "fast": Profile("fast", weight_dtype="bfloat8_b", matmul=HIFI3_FP32, layernorm=HIFI4_FP32, sdpa=HIFI2_FP32),
}
