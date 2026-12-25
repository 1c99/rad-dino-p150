"""Precision profiles for the TTNN encoder: one table with the `fast` and `accurate` rows, and RESIDUAL, which both
rows share (the vendored Profile dataclass has no residual field).

Every precision choice the device graph makes is here; `model.py` reads only this module.
Strings rather than ttnn enums so the table imports (and documents itself) on a host without ttnn.

  accurate  bf16 weights, every matmul / LayerNorm / SDPA at HiFi4 with fp32 dest accumulation.
  fast      the same, except SDPA at HiFi2 (fp32 dest accumulation).
  both      RESIDUAL = fp32 for the token state (the embedding sum, every residual add, the final LayerNorm and its
            weight and bias). Every matmul input, every branch output, the embed table and the block LayerNorms'
            weights stay bf16 (vit.ViTBlock casts each block LayerNorm output to bf16).

Why RESIDUAL is fp32 (arena2 diagnosis, 2026-12-25, 89 used images on the card; logs and scripts in
packaging/evidence/p150/wavefive-r7-9700x/diag-precision2-2026-12-25/). Two terms, one per row that failed on the
first fresh sample (prereg-precision-2026-12-25/):
- The pneumonia probe weights CLS channel 38 by coef / scale = +50.3, 838 times the median channel. That channel
  leaves block 11 as a massive activation (about 230), so the final LayerNorm makes CLS[38] its bias (0.290215) minus
  a small term. A bf16 bias (0.291016) and a bf16 output (one step 0.00195 = 0.098 of logit) shift the logit by -0.001
  to +0.092 on the card (the bf16 CPU reference: -0.006 to +0.087); with this setting -0.015 to -0.002. `fast`
  p_pneumonia_abs_err on person124_bacteria_592.jpeg: 1.10 -> 0.11 of its bound.
- Outside that channel the device error has no dominant op: each block fed the fp32 input injects about what the bf16
  reference block does, and the largest term is the bf16 rounding of the token state at the 24 residual adds (an fp32
  residual alone halves the error). Mean CLS 1 - cos: accurate 5.9e-5 -> 2.8e-5, fast 6.7e-5 -> 3.7e-5 (bf16 CPU
  7.7e-5); worst per-image CLS ratio to the bound 1.02 -> 0.40 (accurate) and 0.93 -> 0.59 (fast). `accurate`
  cls_cosine on NORMAL2-IM-0352-0001.jpeg: 1.02 -> 0.27 of its bound.
Cost: a typecast after each of the 24 block LayerNorms, and 4-byte token state in the 24 adds and 25 LayerNorms.

Why fast does not use bfloat8_b block weights (it did, with HiFi3 matmuls, in 0.1.0). weights.block_tensors folds
LayerScale (lambda1 / lambda2, max/min ratio 22 to 7e4 per tensor) into the proj_w / fc2_w output columns. bfloat8_b
shares one exponent per 16 values of a tile row, here 16 adjacent output columns, so a column scaled far below its
neighbours loses its mantissa or is flushed to zero. The accuracy check v2 (tt-med docs/GATES_V2_PREREG.md) failed
`fast` on its CLS rows of the `sample` and `heldout` splits for this reason (2026-12-15, packaging/evidence/p150/
wavefive-r7-9700x/cleanroom-v2/results.json; that record stays FAIL). On development images (the 16 Kermany
validation images, p150a), keeping only proj_w / fc2_w in bf16 cleared the bound with almost no margin (worst 4-image
group at 0.98 of it); bf16 for all four matmul weights with HiFi4 matmuls left more (worst group 0.70). The check has
not been run on this setting on held-out images.

Why fast's SDPA is not the op default (measured on ttsim with the earlier bfloat8_b setting,
eval/sim/variants.fast.*.json, isolated block03, the weakest block): with sdpa=None (op default) the attention branch
PCC is 0.99424 and chained final_norm fails its gate (0.998911 < 0.9995, eval/sim/fast.cxr_normal.chained.json before
SDPA was set). Changing one field at a time: sdpa HiFi2+fp32acc -> 0.99988, HiFi4+fp32acc -> 0.99990, bf16 weights ->
0.99387, HiFi4 matmuls -> 0.99464. The SDPA accumulator is the error source of the isolated block, not the weights or
the matmul fidelity.
"""

from __future__ import annotations

from tt_rad_dino._vendor.tt_med_common.vit import HIFI2_FP32, HIFI4_FP32, Profile

RESIDUAL = "float32"

PROFILES: dict[str, Profile] = {
    "accurate": Profile("accurate", weight_dtype="bfloat16", matmul=HIFI4_FP32, layernorm=HIFI4_FP32, sdpa=HIFI4_FP32),
    "fast": Profile("fast", weight_dtype="bfloat16", matmul=HIFI4_FP32, layernorm=HIFI4_FP32, sdpa=HIFI2_FP32),
}
