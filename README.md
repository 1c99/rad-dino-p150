**Research use only. Not a medical device. Not for diagnosis or treatment.**

# RAD-DINO on Tenstorrent p150a

Microsoft's RAD-DINO chest X-ray encoder running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference backend and an HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/rad-dino-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/rad-dino-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Embeds one chest X-ray (JPEG or PNG) into the 768-value CLS embedding of RAD-DINO, a ViT-B/14 trained with DINOv2 self-supervision. The 37 x 37 patch tokens are available on request.
- Runs the TTNN port on the p150a (`tt`) or the fp32 PyTorch reference on any CPU (`cpu_fp32`), in two precision profiles: `fast` (the default, attention at HiFi2) and `accurate` (attention at HiFi4). Both keep bf16 weights and an fp32 residual stream.
- Serves `POST /predict`, `GET /health` and `GET /info` with FastAPI.
- Ships a pneumonia linear probe on the CLS embedding, for demonstration only.

## Results on Tenstorrent p150a

| measurement (p50, N=50) | `fast` 0.2.2 | `fast` 0.3.0 | `accurate` 0.2.2 | `accurate` 0.3.0 | unit |
| --- | --- | --- | --- | --- | --- |
| Encoder, device trace replay | 13.1 | 14.3 | 13.8 | 14.7 | ms |
| Python `model(jpeg)` call | 25.6 | 27.6 | 26.4 | 27.5 | ms |
| Served `POST /predict`, client wall | 28.0 | 29.9 | 28.4 | 29.8 | ms |

0.3.0 is slower than 0.2.2 on every row (p50, 0.2.2 to 0.3.0): encoder trace replay 13.1 to 14.3 ms (`fast`) and 13.8 to 14.7 ms (`accurate`), Python `model(jpeg)` call 25.6 to 27.6 ms (`fast`) and 26.4 to 27.5 ms (`accurate`), served `POST /predict` 28.0 to 29.9 ms (`fast`) and 28.4 to 29.8 ms (`accurate`).

Measured 2026-12-26 on the test PC's p150a: 0.2.2 and 0.3.0 ran alternately, 4 pairs, one process per block of `code/scripts/bench.py --speed-table` (N=50 after 5 warm-up calls); each cell is the median of the 4 run p50 values. One long-running background job was on the host, and no image build, test run or compile was seen during any block. The 16 blocks (one version and profile each) started at a 1-minute load average under 2.5 on 16 threads, and the blocks used stayed at or under 3.03. One block rose above 3 and was repeated once; the repeat is used as measured. Every run: [`packaging/evidence/p150/wavefive-r7-9700x/speed-v030-quiet-2026-12-26/`](packaging/evidence/p150/wavefive-r7-9700x/speed-v030-quiet-2026-12-26/). An earlier A/B run of the same day, with more load on the host, is kept as a raw record in [`speed-v030-2026-12-26/`](packaging/evidence/p150/wavefive-r7-9700x/speed-v030-2026-12-26/) and is not used here.

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a** (it runs; accuracy is in [Accuracy](#accuracy)).

Every speed row and how it was measured: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Quickstart

**Install.**

```bash
git clone https://github.com/1c99/rad-dino-p150
cd rad-dino-p150
pip install -e ".[server]"
```

**Run.**

```python
from tt_rad_dino import RadDino

with RadDino.from_pretrained(backend="cpu_fp32") as m:   # backend="tt" on a p150a
    out = m("code/tt_rad_dino/samples/cxr_normal.jpeg")
print(out.to_dict()["cls"][:4])
```

**Serve.**

```bash
RAD_DINO_BACKEND=tt python -m uvicorn --port 20000 --lifespan on tt_rad_dino.server.app:app
```

More: [PYTHON.md](PYTHON.md) (Python API), [SERVING.md](SERVING.md) (HTTP server).

## Accuracy

This check asks one question: does the p150a give the same answer as the same model on a CPU? It does not measure how often the model is right on real cases (clinical or task accuracy).

Accuracy check v2 compares each p150a output with the fp32 output of the same model on a CPU.
The p150a computes in lower precision than an fp32 CPU, so its answer differs a little from the fp32 answer. To judge how much difference is normal, the same model also ran in bf16 on the CPU. How far that bf16 CPU answer lands from the fp32 answer (`e_ref`) is the **bf16 envelope**: how much the answer naturally moves at bf16 precision. A row passes when the p150a's distance from the fp32 answer (`d_device`) is at most 1.5 x `e_ref` plus a small floor; together that is the `bound`. The rule, the factor and the floors were fixed before anything was measured ([pre-registration](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_PREREG.md)). An [addendum](https://github.com/1c99/tt-med/blob/main/docs/GATES_V2_1_ADDENDUM.md) of 2026-12-16 added two rules. It changed no constant and re-scored no result, and it discloses two ports measured before it.

| profile | rows | PASS | FAIL | NO-DATA | NOT-GATED | INCONCLUSIVE |
| --- | --- | --- | --- | --- | --- | --- |
| `accurate` | 9 | 9 | 0 | 0 | 0 | 0 |
| `fast` | 9 | 7 | 2 | 0 | 0 | 0 |

Port verdict: **FAIL** (one failed row makes the port FAIL). Scored on 2026-12-15 on the test PC's p150a, code at `b838464`.

Rows that did not pass:

- `fast`, sample, cls_cosine: device vs fp32 0.99984, d_device 0.0001599 > bound 8.096e-05 (e_ref 4.731e-05): **FAIL**, outside the bf16 envelope (by design: bfloat8_b (bfp8) block weights); `accurate` passes this row.
- `fast`, heldout, cls_cosine: device vs fp32 0.999837, d_device 0.0001635 > bound 0.0001491 (e_ref 9.272e-05): **FAIL**, outside the bf16 envelope (by design: bfloat8_b (bfp8) block weights); `accurate` passes this row.

In the code that was scored, `fast` used bfloat8_b (bfp8) block weights, which are less precise than bf16 by design, so its rows could fall outside the bf16 envelope. Its agreement with fp32 is the `device vs fp32` value.

This run used the code at commit `b838464`. The code changed after the run. On the same card, every device output of both profiles (80 outputs per profile) is bit-identical before (`408adb8`) and after (`c5c74d3`) the change, so the result held through 0.2.2 ([`bitcheck/`](packaging/evidence/p150/wavefive-r7-9700x/bitcheck/README.md)). 0.3.0 changes the outputs of both profiles, so this result does not describe 0.3.0.

### 0.3.0: a separate check on fresh images (2026-12-25)

The record stays first: the check of 2026-12-15 above, **FAIL** 16/18. What follows are later, separate measurements.

0.3.0 carries the residual stream and the final LayerNorm in fp32 in both profiles, and `fast` keeps bf16 weights. It
was checked with the same v2 rule on 16 Kermany test images that no earlier run, tuning or diagnosis of this port had
used, fixed by a [pre-registration](packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-fresh2-2026-12-25/PREREG_PRECISION_FRESH2.md) committed before any output for them existed.
Each profile has 60 rows: 4 groups of 4 images, and each image alone.

| precision settings, on these 16 images | `fast` rows PASS | `accurate` rows PASS |
| --- | --- | --- |
| 0.1.0 to 0.2.2 | 41 of 60 | 59 of 60 |
| 0.3.0 | 60 of 60 | 60 of 60 |

- This is a separate check on a new sample. It is not a re-score of the result above, which stays FAIL.
- An [earlier pre-registration](packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-2026-12-25/PREREG_PRECISION_2026-12-25.md) (run 2026-12-24) tested the `fast` weight change
  alone on 16 other images. Each profile still failed one row there (59 of 60). That result stays on record.
- One kind of row can still fail: a single image's pneumonia probability where the bf16 CPU reference's own error
  happens to cancel. One such row failed on the already-used images of the diagnosis.
- The scored runs used the development tree. On the same p150a, the release runtime code (run on `code/` tree `d25e8dbe` (working commit `a043e7d`); its runtime files are identical to those of `code/` tree `8e2b6fc` (the two trees differ only in two docs, the two `v2_fresh*.py` check scripts and their tests); the only later change under `code/` is the name of one metadata key served by `/info` (and its test))
  gives bit-identical outputs to the scored code: every stage of the two shipped samples, and the CLS embedding, patch tokens and probe logit of all 32
  images of both fresh samples, in both profiles ([`identity/`](packaging/evidence/p150/wavefive-r7-9700x/identity-v030-2026-12-26/)).

Every row: [`results.json`](packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-fresh2-2026-12-25/results.json), summary in
[`RESULT.md`](packaging/evidence/p150/wavefive-r7-9700x/prereg-precision-fresh2-2026-12-25/RESULT.md).

### 0.3.0: the frozen check, re-run (2026-12-26)

The frozen check above, re-run once on the fixed code (2026-12-26, p150a): **PASS** 18/18 (`fast` 9/9, `accurate` 9/9, largest d / bound 0.469, no row PASS -> FAIL). The 2026-12-15 result, **FAIL** 16/18, stays first on record. This is a re-measurement, not a held-out test: the rows that failed were the target of the root-cause work, so the held-out evidence is the fresh check (60/60 per profile). It ran on development commit `fdf58db`; on the same card, the release runtime code (run on `code/` tree `d25e8dbe` (working commit `a043e7d`); its runtime files are identical to those of `code/` tree `8e2b6fc` (the two trees differ only in two docs, the two `v2_fresh*.py` check scripts and their tests); the only later change under `code/` is the name of one metadata key served by `/info` (and its test)) gives bit-identical outputs to that commit on the two shipped samples and the 32 fresh images (the gate and heldout images of this check were not compared). One deviation from the record's environment: the device process ran without the canonical CPU variables; scoring the saved device outputs again with them gave identical rows. Every row: [`RESULT.md`](packaging/evidence/p150/wavefive-r7-9700x/g1-frozen-v2-rerun-2026-12-26/RESULT.md) and [`results.json`](packaging/evidence/p150/wavefive-r7-9700x/g1-frozen-v2-rerun-2026-12-26/results.json).

The speed numbers above come from separate runs, not from these checks. Commit hashes on this page (for example `b838464`) are from the development history, which is not public, so they cannot be looked up in this repository. `results.json` records the commit of the run, and `build_info.json` records the sha256 of the `code/` folder this release ships.

Every row with its numbers: [docs/ACCURACY.md](docs/ACCURACY.md). Evidence: [`cleanroom-v2/results.json`](packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json), [`eval/v2/reference_manifest.v2.json`](eval/v2/reference_manifest.v2.json) (reference manifest).

## Limitations

- Research use only. The pneumonia probe is not a pneumonia detector: it was fit on 600 pediatric images of one dataset.
- Frontal chest X-rays are the intended input. Images are resized and centre-cropped to 518 x 518.
- Batch 1, one image per request, one chip.

## Citation

Cite the RAD-DINO paper: F. Pérez-García, H. Sharma, S. Bond-Taylor et al.,
[Exploring Scalable Medical Image Encoders Beyond Text Supervision](https://www.nature.com/articles/s42256-024-00965-w),
Nature Machine Intelligence (2025); preprint [arXiv:2401.10815](https://arxiv.org/abs/2401.10815).

## Model licence and weights

- **Weights are not in this repository and are never redistributed.** The code downloads
  [microsoft/rad-dino](https://huggingface.co/microsoft/rad-dino) at commit
  `110cbc18d5133582e320b43d53bf5c44e410c936` from Hugging Face the first time it runs.
- **Upstream terms.** RAD-DINO is released under the MIT licence
  ([LICENSE](https://huggingface.co/microsoft/rad-dino/blob/main/LICENSE),
  [model card](https://huggingface.co/microsoft/rad-dino)). Its model card states the model is for research
  purposes only and not for clinical practice. Your use of the weights is governed by those terms.
- **Download.** The repository is not gated, so no token is required. If you prefer an authenticated download, or
  your network requires one, log in with your own account first:

  ```bash
  pip install -U "huggingface_hub[cli]"
  hf auth login          # your own Hugging Face token
  hf download microsoft/rad-dino --revision 110cbc18d5133582e320b43d53bf5c44e410c936
  ```

- **Code licence.** The code in this repository is Apache-2.0 ([LICENSE](LICENSE)); third-party attributions are
  in [NOTICE](NOTICE).
- **Data.** The two sample chest X-rays are from the Kermany pediatric chest X-ray dataset, CC BY 4.0. See
  [NOTICE](NOTICE) and `code/tt_rad_dino/samples/README.md`.
