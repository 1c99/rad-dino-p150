# code/scripts

| script | purpose | device |
|---|---|---|
| `fetch_samples.sh` | downloads the Kermany test split (CC BY 4.0, sha256-checked) that the e2e gate and held-out cases and `eval.py` read | no |
| `bench.py` | stage breakdown of warm calls (pre, device, post, e2e; p50 / p99); `--host-only` times the host stages without a device; `--speed-table` writes the card's three rows (trace replay, `model()` call, served `/predict`; p50 / p90 / N) to `packaging/evidence/p150/speed_table.json`, `--compare-gpu` adds the upstream model on CUDA when present; on ttsim every row is labelled `sim` | yes (`--host-only`: no) |
| `profile_ops.py` | `--mode sim`: op counts of one forward from a ttnn graph capture; `--mode hw`: per-op device time under `python -m tracy -r -p` | yes |
| `profile_summary.py` | op tables from a profiler ops CSV or from the JSON `profile_ops.py` writes | no |
| `make_demo.py` | renders `media/*.png` (input crop, patch-token PCA, CLS similarity) from the shipped samples through the Python API, and writes `media/ATTRIBUTION.md` | `--backend tt`: yes |
| `container_smoke.sh` | serves one serve profile of the built package, runs `server/smoke_test.py --expect-backend tt` against it, keeps the evidence, always stops it with `tt-model stop` | yes |
| `eval.py` | embedding agreement with the fp32 CPU reference and the pneumonia linear probe on the pinned gate / held-out splits; fits the probe on `--backend cpu_fp32` | `--backend tt`: yes |
| `kermany.py` | loader of the pinned Kermany parquet mirror (`RAD_DINO_DATA`) | no |
| `make_samples.py` | writes the shipped samples and their `*.reference.json` from the pinned dataset | no |
| `make_goldens.py` | writes the per-stage fp32 goldens that `tests/test_pcc_device.py` compares against | no |
| `stage_pcc.py` | per-stage PCC of a candidate CPU encoder against the goldens, with negative controls | no |
| `split_dupes.py` | images whose bytes appear in more than one eval split | no |

Everything here ships in `code/` on the Hub and inside the image (`source.extra_code` lists `scripts`).
