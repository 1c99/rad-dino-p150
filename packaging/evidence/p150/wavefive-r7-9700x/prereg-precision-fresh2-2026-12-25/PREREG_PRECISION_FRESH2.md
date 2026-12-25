# Pre-registration: the fp32 residual stream and final LayerNorm (both profiles), scored on a second fresh held-out sample

Status: written and committed before any reference or device output exists for the images below. It holds no
measured value on them. Nothing here edits the accuracy check v2 (tt-med `docs/GATES_V2_PREREG.md`), its constants,
a frozen v1 gate, the 2026-12-15 record, or the first pre-registration (`docs/PREREG_PRECISION_2026-12-25.md`) and
its result.

## 1. Background and hypothesis

The v2 result on record is **FAIL, 16 PASS / 2 FAIL** (2026-12-15, port commit `b838464`,
`packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json`). It stays FAIL whatever this run shows.

The first pre-registration (`837a10f`, result `1c845a5`) fixed the `fast` CLS family on 16 fresh images, but each
profile still failed one row there (`prereg-precision-2026-12-25/results.json`): `fast`
`one:person124_bacteria_592.jpeg.p_pneumonia_abs_err` at 1.10 of its bound and `accurate`
`one:NORMAL2-IM-0352-0001.jpeg.cls_cosine` at 1.02. Those 16 images are now used.

A diagnosis on 89 already-used images (`packaging/evidence/p150/wavefive-r7-9700x/diag-precision2-2026-12-25/`)
traced the probe row to the final LayerNorm's bf16 bias and bf16 output in CLS channel 38, which the probe weights
838 times the median channel, and the CLS row to the bf16 rounding of the residual stream. The setting below was
chosen from that diagnosis. On those 89 images it failed one per-image row: `accurate` p_pneumonia_abs_err on
person153_bacteria_726.jpeg (1.39 of its bound; the base profiles fail it at 4.61 and 6.14), an image where the bf16
reference's own logit error cancels to 0.006 against its rms of 0.056. A row of that kind can fail here too.

**H.** On a second fresh held-out sample, both profiles of this branch pass every v2 row (60 + 60), and no row that
the base profiles (`d1e46e7`) or the 0.1.0 `fast` profile (`de49867`) pass on the same images fails for this branch.

## 2. The change under test

`code/tt_rad_dino/tt/profiles.py` `RESIDUAL = "float32"`, read by `tt/model.py` (commit `4d377ee`):

| | block weights | matmuls / LayerNorm / SDPA | residual stream, final LayerNorm (weight, bias, output) | matmul inputs |
|---|---|---|---|---|
| 0.1.0 `fast` (`de49867`) | bfloat8_b | HiFi3 / HiFi4 / HiFi2 | bf16 | bf16 |
| base `fast` (`d1e46e7`) | bf16 | HiFi4 / HiFi4 / HiFi2 | bf16 | bf16 |
| base `accurate` (`d1e46e7`, = 0.1.0) | bf16 | HiFi4 / HiFi4 / HiFi4 | bf16 | bf16 |
| `fast` (this branch) | bf16 | HiFi4 / HiFi4 / HiFi2 | fp32 | bf16 |
| `accurate` (this branch) | bf16 | HiFi4 / HiFi4 / HiFi4 | fp32 | bf16 |

All with fp32 dest accumulation. The setting is fixed by this commit; no result of this run can change it. Apart
from it, `code/` differs from `d1e46e7` only in two added keys of `api.profile_row` (`residual`, `final_norm`),
host tests, docstrings and the run script of this file (`code/scripts/v2_fresh2.py`).

## 3. The fresh sample

- **Pool:** the `heldout` list of `eval/splits.json` (345 Kermany *test* images in the half this port reserves as
  never used to choose precision).
- **Excluded before selection** (each listed in `eval/v2/fresh2-2026-12-25/sample.json`, field `excluded`): the 4
  `gate` and 4 `heldout` images of `code/tt_rad_dino/tests/e2e_subsets.json`, the 16 DEV images (Kermany
  validation), both images of the cross-split duplicate in `eval/split_dupes.json`, the 16 images of the first
  fresh sample, the 89 images of the arena2 diagnosis (`v2_fresh2.diagnosis_images`, the same list as the
  evidence's `scripts/diagset.py`), and every pool image whose patient key equals the key of any of those.
  301 images remain eligible.
- **Rule** (as in the first pre-registration): per label, sort the eligible images by the `sha256` of their bytes,
  lowest first, and take the first 8, skipping an image whose patient is already taken.
- **Groups:** `fresh2_k` (k = 0 to 3) is NORMAL ranks 2k, 2k+1 and PNEUMONIA ranks 2k, 2k+1.

| # | label | file (Kermany test) | sha256, first 16 | group |
|---|---|---|---|---|
| 0 | NORMAL | `NORMAL2-IM-0361-0001.jpeg` | `1c66b1830670a0d1` | fresh2_0 |
| 1 | NORMAL | `NORMAL2-IM-0079-0001.jpeg` | `1d14b06e9837eae4` | fresh2_0 |
| 2 | NORMAL | `NORMAL2-IM-0019-0001.jpeg` | `1e054ed36680f5f2` | fresh2_1 |
| 3 | NORMAL | `NORMAL2-IM-0123-0001.jpeg` | `1f5f318a79b80bdc` | fresh2_1 |
| 4 | NORMAL | `NORMAL2-IM-0292-0001.jpeg` | `220c68fda9b7f3e5` | fresh2_2 |
| 5 | NORMAL | `NORMAL2-IM-0300-0001.jpeg` | `2306c4ea7f32bba1` | fresh2_2 |
| 6 | NORMAL | `IM-0103-0001.jpeg` | `2399707ead03e0f2` | fresh2_3 |
| 7 | NORMAL | `NORMAL2-IM-0333-0001.jpeg` | `23a6157210bf7a7f` | fresh2_3 |
| 8 | PNEUMONIA | `person1670_virus_2886.jpeg` | `0e8582417d508883` | fresh2_0 |
| 9 | PNEUMONIA | `person3_virus_16.jpeg` | `107bd49e81e389e4` | fresh2_0 |
| 10 | PNEUMONIA | `person94_bacteria_457.jpeg` | `1095da09d8f8846b` | fresh2_1 |
| 11 | PNEUMONIA | `person154_bacteria_728.jpeg` | `1120184e63aa90eb` | fresh2_1 |
| 12 | PNEUMONIA | `person1651_virus_2855.jpeg` | `12d1f61650c0cc88` | fresh2_2 |
| 13 | PNEUMONIA | `person139_bacteria_666.jpeg` | `1454a05d539624c1` | fresh2_2 |
| 14 | PNEUMONIA | `person46_virus_96.jpeg` | `17f40e197e6107e5` | fresh2_3 |
| 15 | PNEUMONIA | `person34_virus_76.jpeg` | `193162bacaa068ab` | fresh2_3 |

Full digests: `sample.json` (sha256 `d298fcd350369a6dbbb21780b044251ec0d86edb672288d96e3e113a4a3b8f43`).
`python code/scripts/v2_fresh2.py select` and `tests/test_v2_fresh2.py` check it against the rule; the `refs` and
`device` steps check every image's bytes and label against the dataset before use.

**Prior use.** None of the 16 images was in any v2 run, in DEV, in either diagnosis, in any ttsim or per-image
device run, or in any precision choice. They are among the 345 images of the v1 full held-out evaluation of
2026-12-10 (0.1.0 profiles), which stored only statistics over all 345 and chose nothing.

## 4. Measurement

1. **References** (WAVEFIVE CPU, the canonical environment of GATES_V2_PREREG section 5): `v2_fresh2.py refs` at
   this commit with a clean tree; fp32 and bf16 by `cleanroom_v2_port.reference`, unchanged. The manifest
   `eval/v2/fresh2-2026-12-25/reference_manifest.v2.json` is committed before the first device run.
2. **Device** (WAVEFIVE p150a, tt-metal `18b718f8`, worker dispatch, under `~/.p150.lock`): `v2_fresh2.py device`
   through `cleanroom_v2_port.device` (`RadDino.__call__` with the shipped probe), unchanged. Tags:
   `fast_0.1.0` from a clean clone at `de49867`; `fast_base` and `accurate_base` from a clean clone at `d1e46e7`;
   `fast` and `accurate` from a clean clone of this branch at a commit whose `code/` equals this commit's (same git
   tree hash of `code/`, recorded per run).
3. **Score:** `v2_fresh2.py score` writes
   `packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-fresh2-2026-12-25/results.json`.

## 5. Rows and rule

- **Rule:** `gates_v2.evaluate` as frozen: `K = 1.5`, the floors and the type table; the port has no
  `gates_v2.metrics.json`, so no override. Metrics: `cleanroom_v2_port.metrics`, unchanged, each against `ref_fp32`
  on the same images, `e_ref` from `ref_bf16` on the same images.
- **Rows per tag** (all five tags), 60 each: each of the 4 groups with `cls_cosine`, `patch_cosine_mean`,
  `auroc_abs_delta` (12 rows), and each of the 16 images as a 1-image split with `cls_cosine`, `patch_cosine_mean`,
  `p_pneumonia_abs_err` (48 rows). The same rows as the first pre-registration.

## 6. Verdict of H (fixed here)

- **P1:** every row of `fast` and every row of `accurate` (this branch) is PASS (120 rows).
- **P2, no regression:** no row key that is PASS for `fast_base` or `fast_0.1.0` is FAIL for `fast`, and none that
  is PASS for `accurate_base` is FAIL for `accurate`.

**H is INCONCLUSIVE** if any scored row of any tag is INCONCLUSIVE or NO-DATA; otherwise **FAIL** if P1 or P2 does
not hold; otherwise **PASS**. There is no power condition: the base profiles may pass every row of this sample (the
defects are per-image tail events), which H does not need.

Recorded with it and not part of H: each tag's v2 verdict and PASS / FAIL counts over its 60 rows, every row with
`d_dev`, `e_ref`, bound and ratio, and the probe-logit shift through CLS channel 38 per tag and image (expected: up
to about +0.09 for the base tags and the bf16 reference, within about -0.016 to 0 for this branch).

## 7. Rules of the run

- The v2 FAIL of 2026-12-15 and the result of the first pre-registration stay on record. This is a separate check
  of a new setting, not a re-score.
- The first complete run is the result. A rerun is allowed only after an infrastructure fault (card hang, process
  killed for memory), and every run is kept (GATES_V2_PREREG section 6, step 4).
- No change under `code/` after the run. A code change invalidates it; a new setting then needs a new
  pre-registration with images not used here, and these 16 images count as used from the first reference run on.
- Reported as measured and not part of H: the frozen v1 gates at this branch (`test_pcc_device.py`,
  `test_e2e_device.py`, `test_trace_device.py`, both profiles). The outputs are not expected bit-identical to the
  base in either profile.
- Speed of this setting against the base: measured separately (old and new alternating on the card, the shipped
  sample), and reported with the result. The figures in the docs stay marked as measured with the earlier settings.
