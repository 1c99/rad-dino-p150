# Result: the fp32 residual setting on the second fresh held-out sample (docs/PREREG_PRECISION_FRESH2.md)

Run on the WAVEFIVE p150a on 2026-12-25 (KST), tt-metal `18b718f8`, worker dispatch. References at `c92af28` (the
prereg commit; canonical environment, no deviation; manifest committed in `6f5375a` at 16:40, before the device
runs at 17:15). Device and score at `6f5375a`, whose `code/` tree (`83ebb9895454`) equals the prereg commit's. Base
trees `de49867` (`fast_0.1.0`) and `d1e46e7` (`fast_base`, `accurate_base`). Every number is in `results.json`;
this page only reads it. The first and only run; nothing was rerun.

## Verdict of H: PASS

| criterion (prereg section 6) | result |
|---|---|
| P1: every row of `fast` and of `accurate` (this branch) passes | 60 of 60 and 60 of 60 |
| P2: no row PASS for `fast_base` or `fast_0.1.0` and FAIL for `fast`; none PASS for `accurate_base` and FAIL for `accurate` | none |
| no INCONCLUSIVE or NO-DATA row in any tag | none; manifest problems: none |

## Per tag (recorded, not part of H)

| tag | v2 on these 16 images | rows PASS / FAIL | failing rows (d_dev / bound) |
|---|---|---|---|
| `fast_0.1.0` (`de49867`) | FAIL | 41 / 19 | 18 `cls_cosine` rows (all 4 groups, 14 images); `one:person154_bacteria_728.jpeg.p_pneumonia_abs_err` 1.36 |
| `fast_base` (`d1e46e7`) | FAIL | 59 / 1 | `one:person154_bacteria_728.jpeg.p_pneumonia_abs_err` 1.04 |
| `accurate_base` (`d1e46e7`) | FAIL | 59 / 1 | `one:person154_bacteria_728.jpeg.p_pneumonia_abs_err` 1.34 |
| `fast` (this branch) | PASS | 60 / 0 | none |
| `accurate` (this branch) | PASS | 60 / 0 | none |

Worst d_dev / bound per row family, `fast` / `accurate` of this branch (`fast_base`, `accurate_base`): group CLS
0.61 / 0.30 (0.69, 0.69); image CLS 0.62 / 0.31 (0.72, 0.88); group patch 0.61 / 0.60 (0.63, 0.62); image patch
0.61 / 0.60 (0.63, 0.62); image probe probability 0.43 / 0.27 (1.04, 1.34); group AUROC 0 in every tag.

Mechanism check (reported): the probe-logit shift through CLS channel 38 is +0.0766 on person154_bacteria_728.jpeg
for the bf16 CPU reference and all three base tags, and -0.0093 for both profiles of this branch; that row goes
1.04 -> 0.43 (`fast`) and 1.34 -> 0.11 (`accurate`). Over the 16 images the shift spans -0.0001..+0.0898 for the
base tags (bf16 CPU -0.0083..+0.0786) and -0.0150..-0.0024 for this branch, as the prereg expected.

The v2 FAIL of 2026-12-15 and the result of the first pre-registration stay on record; this is a separate check of
a new setting, not a re-score.

## Secondary checks in the same card job (prereg section 7)

- v1 stage gates, `test_pcc_device.py`, every case: 17 passed. The per-stage files the test rewrites under
  `eval/sim/` are kept here as `secondary/pcc_eval_sim/` (the tracked `eval/sim/` files are left as recorded).
- trace == eager (`test_trace_device.py`), `fast` and `accurate`: passed, bitwise equal on both samples
  (`secondary/trace_equal.*.json`).
- v1 e2e (`test_e2e_device.py`), sample, gate and held-out splits, both profiles: 6 passed (`secondary/e2e/`).

Speed: measured separately (old and new alternating). Logs: `refs.log`, `device.log`, `score.log`; job scripts in
`jobs/` (job paths replaced by `<job>`).
