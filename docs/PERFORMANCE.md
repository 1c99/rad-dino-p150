# RAD-DINO on Tenstorrent p150a: performance

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`).
Each cell is read from the evidence file named under its table.

Warm, batch 1, the NORMAL sample (`cxr_normal.jpeg`), 1 command queue, fast dispatch with worker dispatch (11 x 10
grid). Traced CLS and patch tokens equal the untraced ones in every run (`trace` in each run's JSON).

Measured 2026-12-26. 0.2.2 and 0.3.0 ran alternately, 4 pairs, one process per block of `code/scripts/bench.py --speed-table` (N=50 after 5 warm-up calls). Each figure is the median of the 4 runs' own p50 or p90. One long-running background job was on the host, and no image build, test run or compile was seen during any block. The 16 blocks (one version and profile each) started at a 1-minute load average under 2.5 on 16 threads, and the blocks used stayed at or under 3.03. One block rose above 3 and was repeated once; the repeat is used as measured. Load per block: [`blocks.tsv`](../packaging/evidence/p150/wavefive-r7-9700x/speed-v030-quiet-2026-12-26/blocks.tsv).

0.3.0 is slower than 0.2.2 on every row (p50, 0.2.2 to 0.3.0): encoder trace replay 13.1 to 14.3 ms (`fast`) and 13.8 to 14.7 ms (`accurate`), Python `model(jpeg)` call 25.6 to 27.6 ms (`fast`) and 26.4 to 27.5 ms (`accurate`), served `POST /predict` 28.0 to 29.9 ms (`fast`) and 28.4 to 29.8 ms (`accurate`).

## p50

| measurement (p50, N=50) | `fast` 0.3.0 | `accurate` 0.3.0 | `fast` 0.2.2 | `accurate` 0.2.2 | unit |
| --- | --- | --- | --- | --- | --- |
| Encoder, device trace replay | 14.3 | 14.7 | 13.1 | 13.8 | ms |
| Python `model(jpeg_bytes)` call | 27.6 | 27.5 | 25.6 | 26.4 | ms |
| Served `POST /predict`, client wall | 29.9 | 29.8 | 28.0 | 28.4 | ms |

## p90

| measurement (p90, N=50) | `fast` 0.3.0 | `accurate` 0.3.0 | `fast` 0.2.2 | `accurate` 0.2.2 | unit |
| --- | --- | --- | --- | --- | --- |
| Encoder, device trace replay | 14.3 | 14.8 | 13.1 | 13.8 | ms |
| Python `model(jpeg_bytes)` call | 28.0 | 28.2 | 26.0 | 26.7 | ms |
| Served `POST /predict`, client wall | 31.0 | 30.8 | 29.7 | 29.9 | ms |

Source: [`packaging/evidence/p150/wavefive-r7-9700x/speed-v030-quiet-2026-12-26/`](https://github.com/1c99/rad-dino-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/speed-v030-quiet-2026-12-26/), `summary.json` and one JSON per block. The new records name the measured commit, which is not in this repository; they ran on `code/` tree `8e2b6fc` (`code_tree`); the only later change under `code/` is the name of one metadata key served by `/info` (and its test). An earlier A/B run of the same day, with more load on the host, is kept as a raw record in [`speed-v030-2026-12-26/`](../packaging/evidence/p150/wavefive-r7-9700x/speed-v030-2026-12-26/) and is not used here.

The rows published with 0.1.0 to 0.2.2 (`fast` only: 13.1, 24.8 and 26.8 ms p50) are in
[`speed_table.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed_table.json). They describe 0.2.2 and earlier, not 0.3.0.

## Notes

- Both profiles keep bf16 weights, run the matmuls and LayerNorm at HiFi4, accumulate in fp32, feed every matmul bf16 and carry the residual stream and the final LayerNorm in fp32. `fast` (the default) runs attention at HiFi2, `accurate` at HiFi4. The table lives in `code/tt_rad_dino/tt/profiles.py`.
