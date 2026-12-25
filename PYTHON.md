# Python API: RAD-DINO (microsoft/rad-dino) on Blackhole

> **Release v0.3.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


Use this API from Python code (a pipeline, a notebook, a feature-extraction job). You do not need the HTTP server: the server calls this API, so `POST /predict` returns exactly what `model(...).to_dict()` returns, plus the server's request-decode time.

## Install

The `tt` backend needs an environment that already has `ttnn` (a tt-metal `python_env` at `18b718f8cc9c9f15ecec754e28489d1dc915dd81`, v0.81.0-rc1, or the tt-model container). The `cpu_fp32` backend needs only PyTorch. From the root of the model repository (the directory that holds `pyproject.toml` and `code/`):

```bash
pip install -e .                        # the Python API
pip install -e ".[server,test]"         # + the HTTP server and the tests
```

The pip project is the repository's top-level `pyproject.toml`; it installs the package from `code/tt_rad_dino`. There is no `pyproject.toml` inside `code/`, because the container build copies `code/` over the tt-metal tree.

| You want to run | Extras |
|---|---|
| the Python API | none |
| the HTTP server (`tt_rad_dino.server.app`, see `SERVING.md`) | `server` |
| host tests (no device; device tests are skipped): `python -m pytest -q code/tt_rad_dino/tests -m "not device"` | `server,test` |
| device tests: `python -m pytest -q code/tt_rad_dino/tests/test_pcc_device.py code/tt_rad_dino/tests/test_e2e_device.py` | `test` (and `eval` for the split cases) |

## Quickstart

```python
from tt_rad_dino import RadDino

with RadDino.from_pretrained(device_id=0) as m:          # weights -> HF cache, device open, warm-up
    out = m("code/tt_rad_dino/samples/cxr_normal.jpeg")    # Kermany, CC BY 4.0
print(out.to_dict())
```

`examples/quickstart.py` runs this snippet on the shipped sample and writes `examples/output/quickstart.json`. `python examples/quickstart.py --backend cpu_fp32` runs it on any machine.

## `RadDino.from_pretrained(...)`

```python
RadDino.from_pretrained(model_id=None, *, revision=None, profile=None, backend=None, device_id=None,
                        weights_dir=None, warmup=None)
```

| argument | default | meaning |
|---|---|---|
| `model_id` | `microsoft/rad-dino` | weights repo |
| `revision` | `TT_MODEL_WEIGHTS_REVISION`, then `TT_WEIGHTS_REVISION`, then `110cbc18d5133582e320b43d53bf5c44e410c936` | weights commit |
| `profile` | `RAD_DINO_PROFILE`, then `fast` | `fast` or `accurate` (the precision table below) |
| `backend` | `RAD_DINO_BACKEND`, then `tt` | `tt` (TTNN on one p150) or `cpu_fp32` (the fp32 PyTorch reference on the CPU) |
| `device_id` | `TT_DEVICE_ID`, then 0 | the p150 to open |
| `weights_dir` | `RAD_DINO_WEIGHTS_DIR` | a directory with `model.safetensors`, or the file itself, instead of the HF download |
| `warmup` | `RAD_DINO_WARMUP` (`1`) | one call on the shipped sample before returning |

Order of work: the weights are resolved first (`weights_dir`, then `RAD_DINO_WEIGHTS_DIR`, then the HF snapshot at the pinned revision), then the device opens and the weights are uploaded, then the warm-up call runs. A `tt` failure raises; there is no fallback to the CPU. The class carries `DEFAULT_REPO`, `DEFAULT_REVISION`, `DEFAULT_PROFILE`, `MODEL_NAME` and `ENV_PREFIX` (`RAD_DINO`).

| profile | matmul weights | matmuls | attention (SDPA) | LayerNorm | residual stream / matmul inputs |
|---|---|---|---|---|---|
| `fast` | bf16 | HiFi4, fp32 accumulation | HiFi2, fp32 accumulation | HiFi4, fp32 accumulation | fp32 / bf16 |
| `accurate` | bf16 | HiFi4, fp32 accumulation | HiFi4, fp32 accumulation | HiFi4, fp32 accumulation | fp32 / bf16 |

The table lives in `code/tt_rad_dino/tt/profiles.py`; the device graph reads nothing else.

## Warm-up

`warmup=True` (the default) encodes `code/tt_rad_dino/samples/cxr_normal.jpeg` once inside `from_pretrained`, so the first real call does not pay for kernel compilation. `m.boot_ms` records the time of each boot step (`weights`, `device`, `warmup`).

## Call: `m(image, *, return_patch_tokens=False, probe=True)`

One image per call. `image` is a path, the file bytes, a PIL image, or an `H x W` or `H x W x 3` uint8 array. Files must be 8-bit JPEG or PNG; images of more than 50,000,000 pixels, with an aspect ratio above 4, in a 16-bit or float mode, or truncated raise `tt_rad_dino.api.InputError` (a `ValueError`; 16-bit images are refused rather than rescaled, so window them to 8-bit first). A PIL image must come from a JPEG or PNG file or be built in memory; a PNG that is already decoded (`.load()` called) in RGB, RGBA or LA mode is refused, because its source bit depth is no longer known, so pass the path, the bytes, or the image straight from `Image.open()`. Any other PIL image, `.copy()` or `.convert()` of an opened file included, is trusted to be 8-bit: Pillow decodes a 16-bit colour PNG to 8 bits by dropping the low byte, and that cannot be detected afterwards. It is converted to RGB, resized so its shorter edge is 518 px (bicubic), centre-cropped to 518 x 518 and normalised with mean 0.5307 and std 0.2583, as the upstream processor does. `return_patch_tokens=True` keeps the patch tokens; `probe=False` skips the pneumonia probe.

## Output

`RadDinoOutput`:

| attribute | type | meaning |
|---|---|---|
| `cls` | float32 `(768,)` | CLS token after the final LayerNorm |
| `patch` | float32 `(1369, 768)` or `None` | patch tokens, row `r * 37 + c` is the 14 x 14 patch at row `r`, column `c` of the crop |
| `probe` | `{"logit", "p_pneumonia"}` or `None` | the shipped logistic-regression probe on `cls` (`code/tt_rad_dino/probe/README.md`) |
| `image` | dict | width, height and mode of the input, and the sha256 of the bytes when bytes were given |
| `backend`, `profile` | str | what produced the output |
| `timing_ms` | dict | `preprocess`, `model_call`, `probe`, `total` in ms (`time.perf_counter`) |

`to_dict()` returns the JSON body of `POST /predict` (without `timing_ms.decode`); patch tokens appear there as a base64 `.npy`.

## Lifetime and information

`RadDino` is a context manager; `close()` releases the device and is idempotent. A closed model raises on call. `m.info` returns the backend, profile, precision row, weights repo and revision, device (`{"type": "p150", "device_id", "grid", "dispatch", "simulator"}`, where `dispatch` is the mode `TT_DISPATCH_CORE_TYPE` resolved to (`eth` or `worker`, see SERVING.md), where `simulator` is true when `TT_METAL_SIMULATOR` is set, or `{"type": "cpu"}`) and `boot_ms`; `m.device_info` is the device part. One model owns one chip; calls are not thread-safe, so serialise them (the server holds one lock).

## Tests

```bash
python -m pytest -q code/tt_rad_dino/tests -m "not device"                       # host: API, server, pre/post, reference
python -m pytest -q code/tt_rad_dino/tests/test_pcc_device.py -k "fast and chained"   # device: per-stage PCC gates
python -m pytest -q code/tt_rad_dino/tests/test_e2e_device.py -k "sample and fast"    # device: end to end vs cpu_fp32
```

The v1 frozen gates are not part of the public release; accuracy check v2 results are in `docs/ACCURACY.md`. The split cases of `test_e2e_device.py` read the Kermany test split (`code/scripts/fetch_samples.sh`).

## Limits

- Research use only. Not a medical device, not for diagnosis, and not for any clinical decision.
- The device numbers of this package come from the p150a of the test PC.
- Batch 1, one image per call, one chip.
- The pneumonia probe is a linear probe fit on 600 pediatric images of one dataset; it is not a pneumonia detector.
