**Research use only. Not a medical device. Not for diagnosis or treatment.**

# RAD-DINO on Tenstorrent p150a

Microsoft's RAD-DINO chest X-ray encoder running on one Tenstorrent Blackhole p150a, with an fp32 CPU reference backend and an HTTP server.

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/1c99/rad-dino-p150/actions/workflows/ci.yml/badge.svg)](https://github.com/1c99/rad-dino-p150/actions/workflows/ci.yml)
[![tt-metal 18b718f8](https://img.shields.io/badge/tt--metal-18b718f8-6f42c1)](https://github.com/tenstorrent/tt-metal/tree/18b718f8cc9c9f15ecec754e28489d1dc915dd81)
[![Status: Runs on p150a](https://img.shields.io/badge/status-Runs%20on%20p150a-green)](#results-on-tenstorrent-p150a)

## What it does

- Embeds one chest X-ray (JPEG or PNG) into the 768-value CLS embedding of RAD-DINO, a ViT-B/14 trained with DINOv2 self-supervision. The 37 x 37 patch tokens are available on request.
- Runs the TTNN port on the p150a (`tt`) or the fp32 PyTorch reference on any CPU (`cpu_fp32`), in two precision profiles: `fast` (bfloat8_b block weights, the default) and `accurate` (bf16, HiFi4).
- Serves `POST /predict`, `GET /health` and `GET /info` with FastAPI.
- Ships a pneumonia linear probe on the CLS embedding, for demonstration only.

## Results on Tenstorrent p150a

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Encoder, device trace replay (p50, N=50) | 13.1 | not measured | ms |
| Python `model(jpeg)` call (p50, N=50) | 24.8 | not measured | ms |
| Served `POST /predict`, client wall (p50, N=50) | 26.8 | not measured | ms |

Source: [`speed_table.json`](packaging/evidence/p150/wavefive-r7-9700x/speed_table.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/rad-dino-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`), batch 1 unless stated. Status: **Runs on p150a**.

Every speed row with its N, p90 and evidence file: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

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

## Validation

**Accuracy validation in progress: the p150a outputs are being compared against fp32 reference outputs, using pass criteria fixed before measurement. Results will be published in v0.2.**

## Limitations

- Research use only. The pneumonia probe is not a pneumonia detector: it was fit on 600 pediatric images of one dataset.
- Frontal chest X-rays are the intended input. Images are resized and centre-cropped to 518 x 518.
- Batch 1, one image per request, one chip. Speed for `accurate` was not measured.

## Citation

Cite the RAD-DINO paper: F. Pérez-García, H. Sharma, S. Bond-Taylor et al.,
[Exploring Scalable Medical Image Encoders Beyond Text Supervision](https://www.nature.com/articles/s42256-024-00965-w),
Nature Machine Intelligence (2025).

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
