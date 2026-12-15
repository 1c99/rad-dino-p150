# RAD-DINO on Tenstorrent p150a: performance

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`).
Each cell is read from the evidence file named under its table.

Warm, batch 1, the NORMAL sample (`cxr_normal.jpeg`), `fast` profile, 1 command queue, fast dispatch with
worker dispatch (11 x 10 grid). p50 and p90 over N calls after 5 warm-up calls. Traced CLS and patch tokens
equal the untraced ones (`speed_table.json` `trace`).

## p50

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Encoder, device trace replay, input on the device (N=50) | 13.1 | not measured | ms |
| Python `model(jpeg_bytes)` call (N=50) | 24.8 | not measured | ms |
| Served `POST /predict`, client wall (N=50) | 26.8 | not measured | ms |

Source: [`speed_table.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed_table.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/rad-dino-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## p90

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Encoder, device trace replay, input on the device (N=50) | 13.1 | not measured | ms |
| Python `model(jpeg_bytes)` call (N=50) | 25.0 | not measured | ms |
| Served `POST /predict`, client wall (N=50) | 28.4 | not measured | ms |

Source: [`speed_table.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed_table.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/rad-dino-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Notes

- `fast` (the default) stores the transformer-block matmul weights as bfloat8_b (the patch embedding stays bf16) and runs the matmuls at HiFi3 and attention at HiFi2. `accurate` keeps bf16 weights and runs every matmul and attention at HiFi4. Both keep LayerNorm at HiFi4, accumulate in fp32 and carry bf16 activations. The table lives in `code/tt_rad_dino/tt/profiles.py`.
- Speed for `accurate` was not measured.
