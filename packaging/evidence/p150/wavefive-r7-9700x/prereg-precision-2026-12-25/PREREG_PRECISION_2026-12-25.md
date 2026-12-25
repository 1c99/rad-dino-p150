# Pre-registration: the 2026-12-25 `fast` precision change, scored on a fresh held-out sample

Status: written and committed before any reference or device output exists for the images below. It holds no
measured value on them. Nothing here edits the accuracy check v2 (tt-med `docs/GATES_V2_PREREG.md`), its constants,
a frozen v1 gate or a recorded result.

## 1. Background and hypothesis

The v2 result on record is **FAIL, 16 PASS / 2 FAIL** (scored 2026-12-15 at port commit `b838464`,
`packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json`). The two failing rows are `fast` CLS rows:
`fast:sample.cls_cosine` at 1.98 of its bound and `fast:heldout.cls_cosine` at 1.10. A diagnosis on development
images (2026-12-24, not in this repository) traced them to the 0.1.0 `fast` profile storing the LayerScale-folded
`proj_w` / `fc2_w` as bfloat8_b, which flushes their small-gamma output columns. That record stays FAIL whatever
this run shows.

**H.** The `fast` profile of this branch passes the frozen v2 rule on every CLS row of a fresh held-out sample, and
turns no row that the 0.1.0 `fast` profile passes on the same sample into a FAIL. `accurate` is unchanged.

## 2. The change under test

`code/tt_rad_dino/tt/profiles.py`, row `fast`:

| | weights (qkv, proj, fc1, fc2) | matmuls | LayerNorm | SDPA |
|---|---|---|---|---|
| 0.1.0 `fast` (base `de49867`) | bfloat8_b | HiFi3, fp32 acc | HiFi4, fp32 acc | HiFi2, fp32 acc |
| new `fast` (this branch) | bf16 | HiFi4, fp32 acc | HiFi4, fp32 acc | HiFi2, fp32 acc |
| `accurate` (both) | bf16 | HiFi4, fp32 acc | HiFi4, fp32 acc | HiFi4, fp32 acc |

The new row was chosen on DEV only: the 16 Kermany *validation* images (both shipped samples are among them). It is
fixed by this commit; no result of this run can change it. Apart from this row, `code/` differs from `de49867` only
in host tests, one comment and the run script of this file (`code/scripts/v2_fresh.py`).

## 3. The fresh sample

- **Pool:** the `heldout` list of `eval/splits.json`: the Kermany *test* images in the patient-parity half that this
  port reserves as never used to choose precision (345 images).
- **Excluded before selection** (every one is listed in `eval/v2/fresh-2026-12-25/sample.json`, field `excluded`):
  the 4 `gate` and 4 `heldout` images of `code/tt_rad_dino/tests/e2e_subsets.json` (the v1 e2e splits and the v2
  scored splits), the 16 DEV images, both images of the one cross-split duplicate in `eval/split_dupes.json`, and
  every pool image whose patient key (`kermany.Record.patient`) equals the key of any of those images.
  337 images remain eligible.
- **Rule:** per label, sort the eligible images by the `sha256` of their bytes (the field in `eval/splits.json`),
  lowest first, and take the first 8, skipping an image whose patient is already taken. This continues the rule of
  the e2e subsets ("the 2 lowest-sha256 images of each label"), which took the first 2.
- **Groups:** group `freshk` (k = 0 to 3) is NORMAL ranks 2k, 2k+1 and PNEUMONIA ranks 2k, 2k+1, so 2 + 2 images
  like the frozen gate and heldout splits.

| # | label | file (Kermany test) | sha256, first 16 | group |
|---|---|---|---|---|
| 0 | NORMAL | `NORMAL2-IM-0238-0001.jpeg` | `05e7a6e94e6d99fa` | fresh0 |
| 1 | NORMAL | `NORMAL2-IM-0237-0001.jpeg` | `05f4dcb417b5aa79` | fresh0 |
| 2 | NORMAL | `NORMAL2-IM-0132-0001.jpeg` | `06459d0427c03456` | fresh1 |
| 3 | NORMAL | `NORMAL2-IM-0347-0001.jpeg` | `06ddc86bac9b0c8b` | fresh1 |
| 4 | NORMAL | `NORMAL2-IM-0229-0001.jpeg` | `077cfa804985c903` | fresh2 |
| 5 | NORMAL | `NORMAL2-IM-0141-0001.jpeg` | `09243f360dc56f8b` | fresh2 |
| 6 | NORMAL | `NORMAL2-IM-0267-0001.jpeg` | `098546dad09a43da` | fresh3 |
| 7 | NORMAL | `NORMAL2-IM-0352-0001.jpeg` | `1aa2861aa60a0a03` | fresh3 |
| 8 | PNEUMONIA | `person100_bacteria_479.jpeg` | `0267d78a39cae2c3` | fresh0 |
| 9 | PNEUMONIA | `person124_bacteria_592.jpeg` | `029868c1f29b8203` | fresh0 |
| 10 | PNEUMONIA | `person1_virus_7.jpeg` | `080a3d4b578b4b3c` | fresh1 |
| 11 | PNEUMONIA | `person22_virus_55.jpeg` | `09156e5fd095c2e3` | fresh1 |
| 12 | PNEUMONIA | `person121_bacteria_576.jpeg` | `09206ffe61816d99` | fresh2 |
| 13 | PNEUMONIA | `person55_virus_110.jpeg` | `0cd683ccdbe1a7c3` | fresh2 |
| 14 | PNEUMONIA | `person1657_virus_2864.jpeg` | `0dde6f12edf2c513` | fresh3 |
| 15 | PNEUMONIA | `person56_virus_112.jpeg` | `0df8b23400330b61` | fresh3 |

Full digests: `sample.json` (sha256 `f9f670d34f43669060456680b823270284deb361844b991b8466c041ec5d95cd`).
`python code/scripts/v2_fresh.py select` and `tests/test_v2_fresh.py` check it against the rule; the `refs` and
`device` steps check every image's bytes and label against the dataset before use.

**Prior use.** None of the 16 images was in any v2 run, in DEV, in the diagnosis, in any ttsim or per-image device
run, or in any precision choice. They are among the 345 images of the v1 full held-out evaluation of 2026-12-10
(0.1.0 profiles), which stored only statistics over all 345 (probe |delta|, AUROC, cosine summaries) and chose
nothing.

## 4. Measurement

1. **References** (WAVEFIVE CPU, the canonical environment of GATES_V2_PREREG section 5, under `~/.ram.lock`):
   `v2_fresh.py refs` at this commit with a clean tree; fp32 and bf16 by `cleanroom_v2_port.reference`, unchanged.
   The manifest `eval/v2/fresh-2026-12-25/reference_manifest.v2.json` is committed before the first device run.
2. **Device** (WAVEFIVE p150a, tt-metal `18b718f8`, worker dispatch, under `~/.p150.lock`): `v2_fresh.py device`
   through `cleanroom_v2_port.device` (`RadDino.__call__` with the shipped probe), unchanged.
   Tags `fast_0.1.0` and `accurate_base` come from a clean clone at `de49867`; tags `fast` and `accurate` from a
   clean clone of this branch at a commit whose `code/` equals this commit's (the same git tree hash of `code/`,
   recorded per run in `results.json`).
3. **Score:** `v2_fresh.py score` writes
   `packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-2026-12-25/results.json`.

## 5. Rows and rule

- **Rule:** `gates_v2.evaluate` as frozen: `K = 1.5`, the floors and the type table; the port has no
  `gates_v2.metrics.json`, so no override. Metrics: `cleanroom_v2_port.metrics`, unchanged, each against `ref_fp32`
  on the same images, `e_ref` from `ref_bf16` on the same images.
- **Rows per tag** (`fast_0.1.0`, `fast`, `accurate`), 60 each:
  - each of the 4 groups with the frozen held-out metric list `cls_cosine`, `patch_cosine_mean`, `auroc_abs_delta`
    (12 rows);
  - each of the 16 images as a 1-image split with the frozen sample metric list `cls_cosine`,
    `patch_cosine_mean`, `p_pneumonia_abs_err` (48 rows).

  The rows on record that failed were one of each kind (a 1-image and a 4-image split), so both kinds are scored.

## 6. Verdict of H (fixed here)

- **P1, the failing family is fixed:** every `cls_cosine` row of `fast` (4 groups + 16 images) is PASS.
- **P2, no regression:** no row key that is PASS for `fast_0.1.0` is FAIL for `fast` (all 60).
- **P3, `accurate` untouched:** the `accurate` and `accurate_base` outputs (CLS, patch tokens, logit) have the same
  tensor sha256.
- **Power:** `fast_0.1.0` fails at least one `cls_cosine` row. If it fails none, this sample cannot show the defect.

**H is INCONCLUSIVE** if any row of a scored tag is INCONCLUSIVE or NO-DATA; otherwise **FAIL** if P1, P2 or P3
does not hold; otherwise **INCONCLUSIVE** if the power check fails; otherwise **PASS**.

Recorded with it and not part of H: each tag's v2 verdict over its 60 rows (FAIL if any row fails), and every row
with `d_dev`, `e_ref`, bound and ratio. A `patch_cosine_mean` or `p_pneumonia_abs_err` row that fails for both
`fast_0.1.0` and `fast` does not fail H, but it makes the `fast` v2 verdict on this sample FAIL and is reported.
On DEV the per-image `p_pneumonia_abs_err` row failed on 1 of 16 images for both old and new `fast`, and `accurate`
passed that image at 0.99 of its bound, so such rows are likely.

## 7. Rules of the run

- The v2 FAIL of 2026-12-15 stays on record. This run is a separate check of a new setting, not a re-score.
- The first complete run is the result. A rerun is allowed only after an infrastructure fault (card hang, process
  killed for memory), and every run is kept (GATES_V2_PREREG section 6, step 4).
- No change under `code/` after the run. A code change invalidates it; a new setting then needs a new
  pre-registration with images not used here.
- In the same card job, reported as measured and not part of H: the frozen v1 gates at this branch
  (`test_pcc_device.py` all cases, `test_e2e_device.py` all splits and both profiles, `test_trace_device.py` both
  profiles) and `tt-med-common/tools/bitcheck.py` on `de49867` and this branch (`accurate` must be bit-identical).
- Speed is not measured here. The `fast` speed and accuracy figures in the docs stay marked as the 0.1.0 setting
  until they are re-measured.
