# rad-dino-p150: frozen clean-room v2 on the fixed code, 2026-12-26 (KST)

**On record (first): the v2 result of 2026-12-15, FAIL 16/18 at `b838464`.** It stays as it is.

This re-measurement of the same frozen check on the fixed code: **PASS 18/18** (p150a, one device run, both profiles). It is not a held-out result.

- Code under test: `fdf58db70e8c42fd9ba7e94f2149b03d6fffb98d`. The run's HEAD was `1a064e6a44391a6c12a8b2c12206627ec0166d3c` (adds only PRERUN.md).
- Gate: GATES_V2_PREREG.md sha256 `0c31c02723c235c715cc08d68c0540bd0c048b1862d6a9bab32d6a7d5c390d96`; K = 1.5; manifest sha256 `e5603faaf3cebd0af3946adb51d973a36bdd8daf83384fd7f0867534cb2ff4b8`, problems: none.
- Command: see PRERUN.md and run.sh. Exit 0, 2026-12-25T18:14:50Z to 2026-12-25T18:14:53Z. Host label `wavefive-r7-9700x`, tt-metal 18b718f8.
- Samples: every split of the adapter; 18 rows. Inputs and reference files matched the manifest (preflight.log).
- Largest d/bound: 0.469 (fast:sample.patch_cosine_mean). PASS to FAIL against the record: none.
- These samples are not held out from the fix work (see PRERUN.md). The held-out evidence for the fix is the fresh pre-registered run.

## Deviation from the record's environment

The device process ran without the canonical CPU variables (AVX512, default thread count). The 2026-12-15 run had them
set. The gate requires them for the reference files, which were made under them and were not recomputed.
- Scoring: the saved device outputs were re-scored on the CPU with the canonical variables (no card use):
  `ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2,STRICT ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8` +
  `cleanroom_v2.score`. Every row is identical (results.rescore-canonical-env.json, rescore.log).
- Host side of the device path: the preprocessed pixels of every sample hash the same in both environments.
- The device run itself was not repeated.

## Rows

| row | d_device | bound | d/bound | verdict | 2026-12-15 |
|---|---:|---:|---:|---|---|
| fast:sample.cls_cosine | 3.015e-05 | 8.096e-05 | 0.372 | PASS | FAIL |
| fast:sample.patch_cosine_mean | 9.898e-05 | 0.000211 | 0.469 | PASS | PASS |
| fast:sample.p_pneumonia_abs_err | 0.0002604 | 0.004861 | 0.054 | PASS | PASS |
| fast:gate.cls_cosine | 4.404e-05 | 0.0001941 | 0.227 | PASS | PASS |
| fast:gate.patch_cosine_mean | 0.0001104 | 0.0003826 | 0.289 | PASS | PASS |
| fast:gate.auroc_abs_delta | 0 | 0.002 | 0.000 | PASS | PASS |
| fast:heldout.cls_cosine | 4.889e-05 | 0.0001491 | 0.328 | PASS | FAIL |
| fast:heldout.patch_cosine_mean | 0.000135 | 0.0004399 | 0.307 | PASS | PASS |
| fast:heldout.auroc_abs_delta | 0 | 0.002 | 0.000 | PASS | PASS |
| accurate:sample.cls_cosine | 1.872e-05 | 8.096e-05 | 0.231 | PASS | PASS |
| accurate:sample.patch_cosine_mean | 9.699e-05 | 0.000211 | 0.460 | PASS | PASS |
| accurate:sample.p_pneumonia_abs_err | 9.378e-05 | 0.004861 | 0.019 | PASS | PASS |
| accurate:gate.cls_cosine | 3.376e-05 | 0.0001941 | 0.174 | PASS | PASS |
| accurate:gate.patch_cosine_mean | 0.000103 | 0.0003826 | 0.269 | PASS | PASS |
| accurate:gate.auroc_abs_delta | 0 | 0.002 | 0.000 | PASS | PASS |
| accurate:heldout.cls_cosine | 5.775e-05 | 0.0001491 | 0.387 | PASS | PASS |
| accurate:heldout.patch_cosine_mean | 0.0001284 | 0.0004399 | 0.292 | PASS | PASS |
| accurate:heldout.auroc_abs_delta | 0 | 0.002 | 0.000 | PASS | PASS |
