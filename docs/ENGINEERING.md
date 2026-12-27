# Engineering notes: RAD-DINO on p150a

The first accuracy check failed: 16 of 18 rows passed.\
Causes found, all precision: bfloat8_b block weights in `fast`; for two rows of a later check, bf16 values in the final LayerNorm (the probe row) and, as the largest part of the CLS row, bf16 rounding in the residual stream.\
The fixed settings passed a fresh check on 16 new images (60 of 60 rows per profile) and cost 1.4 to 1.9 ms per served request.

What we changed and why, as of v0.3.0. Times are p50 on one p150a in the test PC. Research use only.

## What runs where

- **Card:** patch embedding, 12 ViT blocks, final LayerNorm.
- **Host:** image decode, resize and crop, patch layout, the pneumonia probe.

## Design choices

- Patch embedding is one matmul plus an add of a constant table that holds the CLS and position terms.
- LayerScale is folded into the weights on the host, so the card runs no separate scaling step.
- No attention mask tensor is built: SDPA masks the 6 padded keys with -inf itself.

No release so far has a measured speed gain over the one before.

## Accuracy

The check asks whether the card gives the same answer as fp32 on a CPU, within a bound set by a bf16 CPU run. It is not clinical accuracy.

**First verdict, on record: FAIL, 16 of 18 rows (2026-12-15).** [Results](../packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json).

1. **`fast` image embedding.**
   Symptom: two `fast` CLS rows out of bound.
   Cause: `fast` stored block weights in bfloat8_b, which shares one exponent per 16 values. With LayerScale folded in, small columns lost their values.
   Fix: bf16 block weights, HiFi4 matmuls.
   Check (2026-12-24, 16 fresh images): every `fast` CLS row passed (20 of 20), but `fast` failed one probe row (59 of 60). `accurate`, which this change did not touch, failed one CLS row (59 of 60). [Record](../packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-2026-12-25/RESULT.md).
2. **Probe probability and one CLS row.**
   Symptom: the two rows that failed in that check (one `fast` probe row, one `accurate` CLS row).
   Cause: the probe weights CLS channel 38 far more than the others, and the bf16 bias and output of the final LayerNorm shift it. The CLS row had no single cause. The largest part was bf16 rounding of the residual stream at the 24 residual adds.
   Fix: fp32 residual stream and fp32 final LayerNorm, both profiles. [Diagnosis](../packaging/evidence/p150/wavefive-r7-9700x/diag-precision2-2026-12-25/README.md).
   Check (2026-12-25, 16 more fresh images): 60 of 60 rows in each profile. The 0.2.2 settings on the same images: `fast` 41, `accurate` 59 of 60. [Record](../packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-fresh2-2026-12-25/RESULT.md).

**Re-measured on the fixed code (2026-12-26):** the original frozen check gave PASS 18 of 18. The first verdict stays FAIL 16 of 18. This is not a held-out test, because the failed rows guided the fix. One deviation: the device run did not set the fixed CPU settings the check uses; scoring the saved outputs again with them gave identical rows. [Record](../packaging/evidence/p150/wavefive-r7-9700x/g1-frozen-v2-rerun-2026-12-26/RESULT.md).

The release code gives bit-identical outputs to the scored code on the two shipped samples and the 32 fresh images. The gate and heldout images of the frozen check were not compared ([identity record](../packaging/evidence/p150/wavefive-r7-9700x/identity-v030-2026-12-26/README.md)).

**Cost of the fixes (p50, 0.2.2 → 0.3.0).** 0.3.0 is slower.

| what is timed | `fast` 0.2.2 → 0.3.0 | `accurate` 0.2.2 → 0.3.0 |
|---|---|---|
| encoder, device trace replay | 13.1 → 14.3 ms | 13.8 → 14.7 ms |
| Python `model(jpeg)` call | 25.6 → 27.6 ms | 26.4 → 27.5 ms |
| served `POST /predict`, client wall | 28.0 → 29.9 ms | 28.4 → 29.8 ms |

Not bit-equal to 0.2.2. Covered by the fresh check above. Source: [speed run, 2026-12-26 (one background job running; load up to 3.03)](../packaging/evidence/p150/wavefive-r7-9700x/speed-v030-quiet-2026-12-26/).

## Tried and didn't help

- **fp32 final LayerNorm alone** (diagnosis on 89 already-used images): probe rows over the bound fell from 6 to 2 (`fast`) and from 2 to 1 (`accurate`), but the CLS error barely moved. Adding the fp32 residual stream cleared the `fast` probe rows and lowered the mean `fast` CLS error from 6.28e-5 to 3.69e-5, so that setting shipped ([diagnosis](../packaging/evidence/p150/wavefive-r7-9700x/diag-precision2-2026-12-25/README.md)).
- **Cutting the patches on the card** (`ttnn.fold`, `RAD_DINO_PATCH_EMBED=device`; tested 2026-12-17, and 0.2.0 shipped it off by default): no speed gain was shown, the outputs were not bit-equal, and one more accuracy row failed. Its trace took 13.3 ms (`fast`) and 14.0 ms (`accurate`), against 13.1 and 13.8 ms with the host cut. These two traces do not time the same work: the card arm's trace also cuts the patches, while the host arm cuts them on the CPU before its trace. The end-to-end rows ran one arm after the other, with other jobs on the host, so they do not settle the speed either ([card test](../docs/DEVICE_PATCH_EMBED_TEST.md)).

## Limits

- The server does not use trace replay. The trace row above is a benchmark, not the served path.
- A single image's probe probability can still fail where the bf16 CPU reference's own error happens to cancel.
- Batch 1, one image per request, one chip. The check used Kermany pediatric chest X-rays.

## Next

None announced.
