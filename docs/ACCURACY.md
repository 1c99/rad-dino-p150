# RAD-DINO on Tenstorrent p150a: accuracy

Port verdict: **FAIL**. `accurate`: 9 PASS; `fast`: 7 PASS, 2 FAIL.

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`). Scored 2026-12-15, port code at `b838464`.

## How the check works

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

Every reference was recomputed from scratch on the test PC, which is why the evidence folder is named `cleanroom-v2`. No earlier reference, gate or result is used.

- `device vs fp32`: the metric of the p150a output against the fp32 output (for a similarity or an agreement, 1 is identical; for an error, 0 is identical).
- `d_device`: that value as a distance from a perfect match. `e_ref`: the same distance for the bf16 CPU output.
- `bound`: 1.5 x `e_ref` plus the floor of the metric's type (similarity 1e-05, agreement 0.001, relative_error 0.002, abs_unitless 0.002, abs_mm 0.1, abs_deg 0.1, psnr_db 1e-05).
- `verdict`: PASS when `d_device` is at most the bound. NO-DATA, NOT-GATED and INCONCLUSIVE rows keep their reason (notes below).
- **PASS** / **FAIL**: inside or outside the bound. A FAIL stays a FAIL.
- **NO-DATA**: the bf16 CPU reference cannot be computed, so there is no envelope. The p150a output is still compared with fp32, and that value is shown.
- **NOT-GATED**: the metric does not compare with fp32 (for example a batch run against a single run). It is reported, not judged.
- **INCONCLUSIVE**: a reference is missing or does not match its manifest.
- The port verdict is FAIL if any row fails, else INCONCLUSIVE if any row is inconclusive, else PASS if any row passes, else NO-DATA.
- Splits: `sample` is the input that ships with the port. `gate` and `heldout` are two fixed sets of cases chosen before the run. The names come from the earlier v1 check, where `gate` cases set the thresholds and `heldout` cases tested them; here both are judged by the same rule. `heldout` means kept out of that choice, not necessarily out of the model's training data.
- Metrics by type: similarity: `cls_cosine`, `patch_cosine_mean`; abs_unitless: `p_pneumonia_abs_err`, `auroc_abs_delta`. Each name says what is compared with fp32 (`cosine`, `pcc`: similarity, 1 is identical; `dice`, `agreement`: overlap, 1 is identical; `err`, `delta`, `nrmse`, `mm`, `deg`: an error, 0 is identical).
- Commit hashes on this page (for example `b838464`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

The code scored on 2026-12-15 (releases up to 0.2.2) used bfloat8_b (bfp8) block weights in `fast`, which are less precise than bf16 by design. A `fast` row outside the bf16 envelope keeps its FAIL; the note says whether `accurate` passes the same row.

0.3.0 changes the outputs of both profiles. The tables below do not describe it; see [0.3.0: fresh check](#030-fresh-check-2026-12-25) and [0.3.0: the frozen check, re-run](#030-the-frozen-check-re-run-2026-12-26).

## `accurate` profile

9 PASS.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sample | cls_cosine | 0.999949 | 5.1e-05 | 4.731e-05 | 8.096e-05 | PASS |  |
| sample | patch_cosine_mean | 0.999881 | 0.0001188 | 0.000134 | 0.000211 | PASS |  |
| sample | p_pneumonia_abs_err | 0.00225532 | 0.002255 | 0.001907 | 0.004861 | PASS |  |
| gate | cls_cosine | 0.999938 | 6.247e-05 | 0.0001227 | 0.0001941 | PASS |  |
| gate | patch_cosine_mean | 0.999875 | 0.000125 | 0.0002484 | 0.0003826 | PASS |  |
| gate | auroc_abs_delta | 0 | 0 | 0 | 0.002 | PASS |  |
| heldout | cls_cosine | 0.999909 | 9.099e-05 | 9.272e-05 | 0.0001491 | PASS |  |
| heldout | patch_cosine_mean | 0.999838 | 0.0001623 | 0.0002866 | 0.0004399 | PASS |  |
| heldout | auroc_abs_delta | 0 | 0 | 0 | 0.002 | PASS |  |

## `fast` profile

7 PASS, 2 FAIL.

| split | metric | device vs fp32 | d_device | e_ref | bound | verdict | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sample | cls_cosine | 0.99984 | 0.0001599 | 4.731e-05 | 8.096e-05 | FAIL | outside the bf16 envelope (by design: bfloat8_b (bfp8) block weights); `accurate` passes this row |
| sample | patch_cosine_mean | 0.999808 | 0.000192 | 0.000134 | 0.000211 | PASS |  |
| sample | p_pneumonia_abs_err | 0.00139129 | 0.001391 | 0.001907 | 0.004861 | PASS |  |
| gate | cls_cosine | 0.999825 | 0.0001751 | 0.0001227 | 0.0001941 | PASS |  |
| gate | patch_cosine_mean | 0.999813 | 0.0001868 | 0.0002484 | 0.0003826 | PASS |  |
| gate | auroc_abs_delta | 0 | 0 | 0 | 0.002 | PASS |  |
| heldout | cls_cosine | 0.999837 | 0.0001635 | 9.272e-05 | 0.0001491 | FAIL | outside the bf16 envelope (by design: bfloat8_b (bfp8) block weights); `accurate` passes this row |
| heldout | patch_cosine_mean | 0.999753 | 0.0002465 | 0.0002866 | 0.0004399 | PASS |  |
| heldout | auroc_abs_delta | 0 | 0 | 0 | 0.002 | PASS |  |

## Code after the run

This run used the code at commit `b838464`. The code changed after the run. On the same card, every device output of both profiles (80 outputs per profile) is bit-identical before (`408adb8`) and after (`c5c74d3`) the change, so the result held through 0.2.2 ([`bitcheck/`](../packaging/evidence/p150/wavefive-r7-9700x/bitcheck/README.md)).

## 0.3.0: fresh check (2026-12-25)

The record stays first: the check of 2026-12-15 above, **FAIL** 16/18. What follows are later, separate measurements.

0.3.0 carries the residual stream and the final LayerNorm in fp32 in both profiles, and `fast` keeps bf16 weights. It
was checked with the same v2 rule on 16 Kermany test images that no earlier run, tuning or diagnosis of this port had
used, fixed by a [pre-registration](../packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-fresh2-2026-12-25/PREREG_PRECISION_FRESH2.md) committed before any output for them existed.
Each profile has 60 rows: 4 groups of 4 images, and each image alone.

| precision settings, on these 16 images | `fast` rows PASS | `accurate` rows PASS |
| --- | --- | --- |
| 0.1.0 to 0.2.2 | 41 of 60 | 59 of 60 |
| 0.3.0 | 60 of 60 | 60 of 60 |

- This is a separate check on a new sample. It is not a re-score of the result above, which stays FAIL.
- An [earlier pre-registration](../packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-2026-12-25/PREREG_PRECISION_2026-12-25.md) (run 2026-12-24) tested the `fast` weight change
  alone on 16 other images. Each profile still failed one row there (59 of 60). That result stays on record.
- One kind of row can still fail: a single image's pneumonia probability where the bf16 CPU reference's own error
  happens to cancel. One such row failed on the already-used images of the diagnosis.
- The scored runs used the development tree. On the same p150a, the release runtime code (run on `code/` tree `d25e8dbe` (working commit `a043e7d`); its runtime files are identical to those of `code/` tree `8e2b6fc` (the two trees differ only in two docs, the two `v2_fresh*.py` check scripts and their tests); the only later change under `code/` is the name of one metadata key served by `/info` (and its test))
  gives bit-identical outputs to the scored code: every stage of the two shipped samples, and the CLS embedding, patch tokens and probe logit of all 32
  images of both fresh samples, in both profiles ([`identity/`](../packaging/evidence/p150/wavefive-r7-9700x/identity-v030-2026-12-26/)).

Every row: [`results.json`](../packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-fresh2-2026-12-25/results.json), summary in
[`RESULT.md`](../packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-fresh2-2026-12-25/RESULT.md).

## 0.3.0: the frozen check, re-run (2026-12-26)

The frozen check above, re-run once on the fixed code (2026-12-26, p150a): **PASS** 18/18 (`fast` 9/9, `accurate` 9/9, largest d / bound 0.469, no row PASS -> FAIL). The 2026-12-15 result, **FAIL** 16/18, stays first on record. This is a re-measurement, not a held-out test: the rows that failed were the target of the root-cause work, so the held-out evidence is the fresh check (60/60 per profile). It ran on development commit `fdf58db`; on the same card, the release runtime code (run on `code/` tree `d25e8dbe` (working commit `a043e7d`); its runtime files are identical to those of `code/` tree `8e2b6fc` (the two trees differ only in two docs, the two `v2_fresh*.py` check scripts and their tests); the only later change under `code/` is the name of one metadata key served by `/info` (and its test)) gives bit-identical outputs to that commit on the two shipped samples and the 32 fresh images (the gate and heldout images of this check were not compared). One deviation from the record's environment: the device process ran without the canonical CPU variables; scoring the saved device outputs again with them gave identical rows. Every row: [`RESULT.md`](../packaging/evidence/p150/wavefive-r7-9700x/g1-frozen-v2-rerun-2026-12-26/RESULT.md) and [`results.json`](../packaging/evidence/p150/wavefive-r7-9700x/g1-frozen-v2-rerun-2026-12-26/results.json).

## Evidence

- [`cleanroom-v2/results.json`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json)
- [`eval/v2/reference_manifest.v2.json`](../eval/v2/reference_manifest.v2.json) (reference manifest)
- [`cleanroom-v2/device.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/device.log)
- [`cleanroom-v2/refs.log`](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/refs.log)
- [`bitcheck/`](../packaging/evidence/p150/wavefive-r7-9700x/bitcheck/)

The reference tensors themselves are not shipped; the manifest records the sha256 of each one.

## Reproduce

The run needs this port installed in the tt-metal Python environment and a p150a. The CPU settings below are the pre-registered ones; `results.json` records them under `host.env`. The references ran with torch `2.11.0+cpu`.

```bash
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python code/scripts/cleanroom_v2.py refs     # fp32 and bf16 CPU references and their manifest
python code/scripts/cleanroom_v2.py device   # every profile on the p150a, then the scores
python code/scripts/cleanroom_v2.py score    # the verdicts again, from the saved outputs
```

The inputs of each split are listed, with their sha256, under `inputs` in the reference manifest. The reference tensors are not shipped: compare the ones you recompute with the sha256 values in the manifest.
