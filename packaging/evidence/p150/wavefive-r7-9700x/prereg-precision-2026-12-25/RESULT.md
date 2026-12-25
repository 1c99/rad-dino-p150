# Result: the `fast` precision change on the fresh held-out sample of docs/PREREG_PRECISION_2026-12-25.md

Run on the WAVEFIVE p150a on 2026-12-24 (KST), tt-metal `18b718f8`, worker dispatch. References at `837a10f`
(canonical environment, no deviation, manifest committed in `9fac971` before the device run). Device and score at
`9fac971`, whose `code/` tree (`ce84ff1c6011`) equals the prereg commit's. Base tree `de49867`. Every number is in
`results.json`; this page only reads it. The first and only run; nothing was rerun.

## Verdict of H: PASS

| criterion (prereg section 6) | result |
|---|---|
| P1: every `cls_cosine` row of the new `fast` passes (4 groups + 16 images) | 20 of 20 pass, worst at 0.93 of its bound |
| P2: no row PASS for `fast_0.1.0` and FAIL for the new `fast` (60 rows) | none |
| P3: `accurate` outputs bit-identical, base and branch | yes (CLS, patch tokens, logit) |
| power: `fast_0.1.0` fails at least one `cls_cosine` row | 19 of 20 fail, worst at 1.95 of its bound |
| no INCONCLUSIVE or NO-DATA row | none; manifest problems: none |

## Not part of H, recorded as measured: the v2 verdict of each profile on these 16 images is FAIL

| tag | rows PASS / FAIL | failing rows (d_dev / bound) |
|---|---|---|
| `fast_0.1.0` (base) | 40 / 20 | 19 `cls_cosine` rows (all 4 groups, 15 of 16 images); `one:person124_bacteria_592.jpeg.p_pneumonia_abs_err` 1.48 |
| `fast` (new) | 59 / 1 | `one:person124_bacteria_592.jpeg.p_pneumonia_abs_err` 1.10 |
| `accurate` | 59 / 1 | `one:NORMAL2-IM-0352-0001.jpeg.cls_cosine` 1.02 |

Worst d_dev / bound per row family, new `fast` (0.1.0 `fast`, `accurate`): group CLS 0.73 (1.45, 0.80); image CLS
0.93 (1.95, 1.02); group patch 0.67 (0.79, 0.67); image patch 0.67 (0.85, 0.67); image probe probability 1.10
(1.48, 0.97); group AUROC 0 in every tag.

So the change removes the CLS failures of the 0.1.0 `fast` on images it was not chosen on, and adds no failure.
`fast` still fails one per-image probe row that the 0.1.0 `fast` also fails, and `accurate`, which this change does
not touch, fails one per-image CLS row. Neither profile passes every v2 row on this sample. The v2 FAIL of
2026-12-15 stays on record; this is not a re-score of it.

## Secondary checks in the same card job (prereg section 7)

- v1 stage gates, `test_pcc_device.py`, every case including the held-out goldens: 17 passed.
- trace == eager (`test_trace_device.py`), `fast` and `accurate`: passed, bitwise equal on both samples
  (`secondary/trace_equal.*.json`).
- v1 e2e (`test_e2e_device.py`), sample, gate and held-out splits, both profiles: 6 passed (`secondary/e2e/`).
- `bitcheck.py`, base against branch, two validation samples, every stage and the traced output: `accurate` 80 of
  80 hashes identical; `fast` 2 of 80 identical (the two inputs), as expected for a changed profile
  (`secondary/bitcheck.*.json`).

Speed was not measured. Logs: `refs.log`, `device.log`, `score.log` (job paths replaced by `<job>`).
