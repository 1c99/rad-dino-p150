# Card test: shared host weight layout and the device patch embed prototype

Two checks on the test PC's p150a (tt-metal `18b718f8`, worker dispatch), both run on 2026-12-17. Commit hashes on
this page are from the development history, which is not public.

## 1. Bit identity of the default path

The host weight layout of rad-dino-p150, h-optimus-0-p150 and midnight-p150 moved to the shared
`tt_med_common.vit_weights` (tt-med-common 0.3.0).

- On the host, tt-med-common's `tests/test_vit_weights.py` shows that the fp32 tensors equal the earlier layout bit
  for bit (`torch.equal`, same key order, full model shapes).
- On the card, `tools/bitcheck.py` of tt-med-common hashed every device output of both profiles before and after the
  change: 80 outputs per profile for rad-dino, 126 each for h-optimus-0 and midnight.

Result: **BIT-IDENTICAL** for all three ports, both profiles. Before: `408adb8`, `38b5139` and `dc32526`. After:
`c5c74d3`, `dd805a2` and `440dc37`. Every tree was clean. This port's record and the commands are in
`packaging/evidence/p150/wavefive-r7-9700x/bitcheck/`.

## 2. A/B: host patch embed (default) against device patch embed

`RAD_DINO_PATCH_EMBED=device` (`code/tt_rad_dino/tt/patch_embed_device.py`) uploads the pixels in ROW_MAJOR layout
and cuts the patches on the device with `ttnn.fold`. Its matmul adds the terms in another order, so it is not
bit-identical to the host path. Both arms ran at `c5c74d3`, `device` first and `host` second.

Decision: **keep `host`**, the default. `device` is not faster on the card, and it misses one more row of the
accuracy check v2.

| check | `device` | `host` |
|---|---|---|
| traced == untraced, 12 blocks, bitwise | equal | equal |
| accuracy check v2 verdict | FAIL (15 PASS, 3 FAIL) | FAIL (16 PASS, 2 FAIL) |
| `speed_table` `config.patch_embed` | `device` | `host` |

- Both arms miss the `fast` sample and heldout `cls_cosine` rows, the two rows `docs/ACCURACY.md` lists. The `host`
  arm gives the same verdict as the shipped `cleanroom-v2/results.json`.
- `device` also misses the `accurate` sample `cls_cosine` row: d_device 8.1018e-05 against a bound of
  1.5 * 4.73086e-05 + 1e-05.
- `ttnn.fold`, `ttnn.pad` and `ttnn.concat` compiled and ran at these shapes.

Warm p50 in ms (p90 in brackets), batch 1, 50 iterations after 5 warm-up:

| profile | row | `device` | `host` |
|---|---|---|---|
| fast | `device_trace` | 13.287 (13.728) | 13.125 (13.165) |
| fast | `model_call` | 57.877 (69.551) | 54.030 (71.713) |
| fast | `served_predict` | 66.869 (83.151) | 64.334 (80.682) |
| accurate | `device_trace` | 13.978 (14.364) | 13.821 (14.210) |
| accurate | `model_call` | 60.519 (77.947) | 60.095 (77.138) |
| accurate | `served_predict` | 69.316 (89.187) | 52.280 (63.262) |

These are A/B numbers, not the release speed numbers:
- Other CPU jobs ran on the PC during the A/B. The host-side rows (`model_call`, `served_predict`) carry that load in
  both arms, so they are slower than the README speed table and are not card numbers.
- `device_trace` keeps the host out of the loop and is the cleaner comparison.
- No evidence file of this A/B ships. The README speed table and `docs/PERFORMANCE.md` are the release speed numbers.

## 3. Reproduce the A/B

On a p150a, in the tt-metal Python environment, from the repository root:

```bash
for PE in device host; do
  export RAD_DINO_PATCH_EMBED=$PE
  python code/scripts/cleanroom_v2.py device    # needs the references of eval/v2/reference_manifest.v2.json
  cp packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json results.$PE.json
  git checkout -- packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json
  for P in fast accurate; do
    python code/scripts/bench.py --backend tt --profile $P --speed-table --iters 50 --warmup 5 --port 20101 \
      --out speed_table.$PE.$P.json
  done
done
unset RAD_DINO_PATCH_EMBED
```

Keep `device` only if the accuracy check v2 misses no row that `host` passes and its warm p50 is lower for
`device_trace` and `model_call` in both profiles.
