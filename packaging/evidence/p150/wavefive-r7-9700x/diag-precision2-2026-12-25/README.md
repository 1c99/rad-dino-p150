# Diagnosis of the two rows that still failed on the first fresh sample (arena2, 2026-12-25)

Diagnosis only. Nothing here is a gate result, and it chose the setting of `fix2/rad-dino-p150-res32`
(`code/tt_rad_dino/tt/profiles.py`, RESIDUAL); the check of that setting is a separate pre-registered run on images
that this diagnosis did not touch (`docs/PREREG_PRECISION_FRESH2.md`).

The rows: new `fast` `one:person124_bacteria_592.jpeg.p_pneumonia_abs_err` (1.10 of its bound) and `accurate`
`one:NORMAL2-IM-0352-0001.jpeg.cls_cosine` (1.02), `prereg-precision-2026-12-25/results.json`.

## Images

89 images, all already used before this diagnosis (`scripts/diagset.py`): the 9 images of the record (shipped sample,
e2e gate 4, e2e heldout 4), the 16 Kermany validation images (DEV), the 16 images of the first fresh sample, and the
24 lowest-sha256 images per label of the `gate` half of `eval/splits.json` minus the e2e gate images.

## Runs (WAVEFIVE, tt-metal `18b718f8`, worker dispatch; 2026-12-25 15:41 to 16:23 KST)

- `scripts/cpu_job.sh` -> `cpu_diag.py`: fp32 and bf16 CPU reference per stage (canonical CPU environment of
  GATES_V2_PREREG section 5, `scripts/env.sh`), and a CPU mirror of the device graph (bf16 weights, fp32 inside each
  op, each op output rounded to its device dtype) with and without an fp32 residual / fp32 final LayerNorm.
- `scripts/card_job.sh` -> `dev_diag.py` on the base tree (`d1e46e7`): the shipped profiles and three levers per
  profile (`+ln32` final LayerNorm in fp32, `+res32` fp32 residual with an fp32 embed table, both), per-stage CLS,
  each block fed the fp32 input (`iso`), and a check that the shipped profiles reproduce the scored outputs of the
  first fresh sample bit for bit (16/16 CLS, 16/16 patch). Then `arm_check.py` through `RadDino.__call__` on four
  trees: base `d1e46e7`; A = branch `arena2/rad-dino-p150-codex` (tree `a9123aab`, final LayerNorm in fp32);
  B1 = `7a6adb7` (same graph as A); B2 = `c9a10d0` (fp32 residual, bf16 embed table; `code/` of this branch apart from
  docs). Then `test_trace_device.py` (trace == eager) for A and B2, both profiles: all bit-identical.
- `analyze.py`, `probe_focus.py`, `iso_probe.py`: the tables in `analysis.log`, `probe_focus.log`, `iso_probe.log`.
- Earlier, from the cached outputs of the first fresh sample only: `cache_probe.py`, `out_rounding.py`, `ch38.py`.

Outputs not committed (size): `cpu_diag.npz` `28e0db25651f0030c83c2a0fea3ea45b8c4ca26bba51b444c93fdde2e54d44b3`,
`cpu_diag.npz.gold.npy` `39cee718f4e82aee75dc2d72c6ac3fe024d9a7f179c1a9fbbdd65446c83aec54`, `dev_diag.npz`
`3bc76d929bb403e73a0fdbf631446142f81607f64e0595b5df0849bd3899fc59`, `arm_base.npz`
`5cc447b9545158408b49044ebe03ca5c6d03145735cb7e0af1760ab978c5514a`, `arm_A.npz` = `arm_B1.npz`
`88dd0f2a10f19295434f617675f837254e8abc8568078891293801f088c6f55d`, `arm_B2.npz`
`88591c35e2523870a957067acff96fa1cde0eace75d50454fff8780a0a8fc0c3`.

## Findings (per-image rows d / (1.5 e_ref + floor), bf16 CPU as e_ref, over the 89 images)

| computation | CLS rows > 1 | patch rows > 1 | probe rows > 1 | mean CLS 1 - cos |
| --- | ---: | ---: | ---: | ---: |
| base `fast` | 0 | 0 | 6 | 6.66e-5 |
| base `accurate` | 1 | 0 | 2 | 5.94e-5 |
| A `fast` / `accurate` | 0 / 0 | 0 / 0 | 2 / 1 | 6.28e-5 / 5.58e-5 |
| B2 `fast` / `accurate` | 0 / 0 | 0 / 0 | 0 / 1 | 3.69e-5 / 2.80e-5 |
| bf16 CPU (the reference) | | | | 7.67e-5 |

1. Probe row: the probe weights CLS channel 38 by coef / scale = +50.3 (median channel 0.060). Channel 38 is a
   massive activation after block 11 (about 230), so the final LayerNorm sets CLS[38] to its bias (0.290215) minus a
   small term. In bf16 the bias is 0.291016 and the output grid step is 0.00195 (0.098 of logit). On the card the
   shipped profiles shift the logit through this channel by -0.001 to +0.092 (bf16 CPU -0.006 to +0.087); A and B2
   by -0.016 to -0.0005. person124 `fast`: 1.10 -> 0.01 (A), 0.11 (B2).
2. CLS row: no dominant channel or block; each block fed the fp32 input injects about the bf16 block's error
   (`iso`). The fp32 residual alone halves the device CLS error (accurate 5.94e-5 -> 3.04e-5); NORMAL2-IM-0352
   `accurate`: 1.02 -> 0.97 (A), 0.27 (B2).
3. The remaining probe row of B2 `accurate` (person153_bacteria_726.jpeg, 1.39) is on an image where the bf16
   reference's logit error is small by cancellation (channel 38 +0.0349, the rest -0.0287; |dlogit| 0.006 against
   its rms of 0.056 over the 89 images), so its bound (0.0043, 0.017 of logit at p = 0.52) is below the device's
   rms logit error (0.016). The base profiles fail that row too (4.61 and 6.14). Outside channel 38 the device logit
   error has a mean of +0.013 to +0.016 against +0.004 for the CPU mirror of the same graph; `iso_probe.log` puts
   most of it in block 10. Not localised further.
