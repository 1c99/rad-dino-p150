# Serving RAD-DINO (microsoft/rad-dino) on Blackhole with tt-model-manager

> **Release v0.3.** The v1 frozen gates, the fp32 reference outputs (`*.reference.json`) and the goldens are not in
> this release; accuracy check v2 results are in `docs/ACCURACY.md`. Commands below that compare
> with those files (the smoke test's reference check, the device accuracy tests) need them.


This repo is the authoring source of the tt-model container package `1c99/rad-dino-p150` (`kind: tt-dit-server`, schema 5.1): `tt-model.yaml` is the manifest, `code/` the port, and `code/tt_rad_dino/server/app.py` the ASGI app uvicorn runs. Weights are a pinned pointer, never baked into the image.

| item | value |
|---|---|
| tt-metal | `https://github.com/tenstorrent/tt-metal.git` @ `18b718f8cc9c9f15ecec754e28489d1dc915dd81` (v0.81.0-rc1), unmodified |
| weights | `microsoft/rad-dino` @ `110cbc18d5133582e320b43d53bf5c44e410c936`, file `model.safetensors` (86.6M float32 parameters, 346 MB), MIT, public and ungated |
| app | `tt_rad_dino.server.app:app` (uvicorn; the ASGI lifespan does weights, then device open and upload, then one warm-up call) |
| device recipe | `ttnn.open_device(device_id, l1_small_size=32768)` plus `dispatch_core_config=DispatchCoreConfig(DispatchCoreType.ETH)` when the dispatch mode is `eth` (`code/tt_rad_dino/tt/device.py`, `TT_DISPATCH_CORE_TYPE` below): 12x10 compute grid with ETH dispatch, 11x10 with worker dispatch |
| hardware | one Blackhole p150 (`hardware: p150`, `mesh_device: P150`, `TT_MESH_SHAPE=1x1`) |
| backends | `RAD_DINO_BACKEND=tt` (pinned in the manifest) or `cpu_fp32` (the fp32 PyTorch reference, for hosts without a device) |

## 1. Run on the host (no Docker)

### 1.1 Any machine, `cpu_fp32` backend

```bash
pip install -e ".[server,test,eval]"
python code/scripts/make_samples.py   # writes the reference the smoke test reads; it is not shipped
RAD_DINO_BACKEND=cpu_fp32 RAD_DINO_PROFILE=fast \
  python -m uvicorn --host 127.0.0.1 --port 20101 --lifespan on tt_rad_dino.server.app:app &
S=$!
python code/tt_rad_dino/server/smoke_test.py --url http://127.0.0.1:20101 --wait 600 \
  --expect-backend cpu_fp32 --profile fast --out mac_cpu_fp32.smoke.json
R=$?; kill -TERM $S; wait $S; echo exit=$R
```

The smoke test prints one `PASS ...` or `FAIL ...` line. It compares with `code/tt_rad_dino/samples/cxr_normal.reference.json`, which is not in this release; without that file it stops with `FileNotFoundError`. `code/scripts/make_samples.py` writes the file on your machine with the fp32 CPU reference: it reads the model weights and the validation split of the Kermany dataset (downloading what is not cached) and rewrites the two sample JPEGs with the same bytes. On the `cpu_fp32` backend the CLS embedding must match it within 1e-4. Both sides then run on your machine, so this checks the server path, not agreement with a shipped reference. The smoke tests in 1.2 and 1.3 and in `container_smoke.sh` read the same file, so create it in that checkout first.

### 1.2 The ttsim simulator, `tt` backend

On a ttsim install (tt-metal at the pin, `TT_METAL_SIMULATOR` set), inside a Linux VM here driven by `limactl`. One forward of one image takes 25 to 55 minutes of simulator time, so skip the warm-up call and run the job detached, so a dropped shell does not kill it:

```bash
limactl shell <vm> bash -lc 'source ~/ttsim-env.sh; cd <repo>; export PYTHONPATH=$PWD/code:$PYTHONPATH;
  export RAD_DINO_BACKEND=tt RAD_DINO_PROFILE=fast RAD_DINO_WARMUP=0 RAD_DINO_WEIGHTS_DIR=<dir with model.safetensors>;
  setsid nohup bash -c "python -m uvicorn --host 127.0.0.1 --port 20101 --lifespan on tt_rad_dino.server.app:app & S=\$!;
    python code/tt_rad_dino/server/smoke_test.py --url http://127.0.0.1:20101 --wait 3600 --expect-backend tt --profile fast --out sim_tt.fast.smoke.json;
    R=\$?; kill -TERM \$S; wait \$S; exit \$R" > sim_tt.fast.log 2>&1; echo $? > sim_tt.fast.exit' &
```

Simulator run times are not hardware latency.

### 1.3 One p150

```bash
pip install -e ".[server,test,eval]"       # into a tt-metal python_env at the pin
python -m pytest -q code/tt_rad_dino/tests/test_pcc_device.py code/tt_rad_dino/tests/test_e2e_device.py
RAD_DINO_BACKEND=tt RAD_DINO_PROFILE=fast python -m uvicorn --host 127.0.0.1 --port 20000 --lifespan on tt_rad_dino.server.app:app &
python code/tt_rad_dino/server/smoke_test.py --url http://127.0.0.1:20000 --wait 1800 --expect-backend tt --profile fast
```

Served on the p150a of the test PC; speed in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## 2. Package, serve, push (Docker)

```bash
TTM=<tt-model-manager checkout>
# offline validation (seconds; no Docker, no device): must print VALID
$TTM/.venv/bin/python -c "from tt_kernel.container_manifest import load_container_manifest as L; m=L('tt-model.yaml', check_sources=True); p=m.resolve_profile(); print('VALID', m.name, m.kind, p.hardware, p.mesh_device)"

# build                                        requires amd64 + Docker
tt-model package --container tt-model.yaml --out <out>

# serve + smoke + stop, once per serve profile  requires amd64 + Docker + p150
bash code/scripts/container_smoke.sh <out>/rad-dino-p150 --profile fast
bash code/scripts/container_smoke.sh <out>/rad-dino-p150 --profile accurate

# publish: overlay the hand-written docs, the pip project and the build record onto the staged dir, then push
#                                              requires the owner
rsync -a PYTHON.md SERVING.md tt-model.yaml pyproject.toml build_info.json examples media patches <out>/rad-dino-p150/
tt-model push <out>/rad-dino-p150 --publish
```

Before publishing, `build_info.json` is rewritten from the real build.

The v0.3.0 package was built from the `v0.3.0` tag and published on 2026-12-27. Its served smoke test passed in both
profiles that day with the development repository's `container_smoke.sh`, which holds the stored reference. 0.3.1
has no new image.

The published README.md is generated from the `card:` block of `tt-model.yaml` by `tt-model package`; the README.md of this directory is developer documentation and is never uploaded.

## 3. The request / response contract

### 3.1 Request (`POST /predict`, `application/json`; unknown fields are a 422)

| field | type | default | meaning |
|---|---|---|---|
| `image` | string | required | base64 of the image file bytes (8-bit JPEG or PNG; up to 32 MiB and 50,000,000 pixels; aspect ratio up to 4) |
| `return_patch_tokens` | bool | `false` | add the 37 x 37 x 768 patch tokens as a base64 float32 `.npy` |
| `probe` | bool | `true` | apply the shipped pneumonia probe |

### 3.2 Response (200)

| field | meaning |
|---|---|
| `model`, `backend`, `profile` | `rad-dino-p150`, the backend and the serve profile that produced the output |
| `image` | width, height and mode of the decoded input, sha256 of its bytes |
| `cls`, `cls_norm` | the 768-value CLS embedding after the final LayerNorm, and its L2 norm |
| `patch_tokens` | when asked for: `{"shape": [1369, 768], "grid": [37, 37], "dtype": "float32", "format": "npy", "data": "<base64>"}` |
| `probe` | `{"logit", "p_pneumonia"}` of the shipped logistic-regression probe |
| `timing_ms` | `decode` (base64, image decode and pre-processing, before the device lock), `lock_wait`, `preprocess`, `model_call`, `probe`, `total` in ms (`time.perf_counter`) |

`GET /`, `GET /health`, `GET /v1/health` (always 200: `{status: ok|starting|error, model, backend, profile, device, error}`), `GET /info` (backend, profile, precision row, weights, device, mesh shape, boot times, source) and `GET /v1/models` (a stub listing the weights repo) complete the API.

### 3.3 Errors

| code | when |
|---|---|
| 400 | `image` is not valid base64, empty, not a JPEG or PNG file, truncated or corrupt, more than 4 times longer on one side than the other, or not 8-bit (16-bit and float images are refused, not rescaled: window them to 8-bit first) |
| 413 | the request body is over 44.8 MB (checked before parsing, with or without a Content-Length), `image` is larger than 32 MiB, or it decodes to more than 50,000,000 pixels |
| 422 | malformed JSON, a missing `image`, a field of the wrong type, or an unknown field |
| 503 | the model is not ready (starting) or is shutting down, or 4 `/predict` calls are already in progress (retry later); the GET routes never wait on `/predict` |
| 500 | inference failed (the detail names the exception), or the output is not finite (the detail names the field) |

The 503 limit is checked after the request body is read and parsed, so each open connection holds its body (up to 44.8 MB) and the parsed request in host memory before it can be refused. Every documented run binds to 127.0.0.1; on an exposed port, put a proxy in front that caps concurrent connections, or start uvicorn with `--limit-concurrency`.

### 3.4 Environment the app reads (lifespan only, never at import)

| variable | default | meaning |
|---|---|---|
| `RAD_DINO_BACKEND` | `tt` | `tt` or `cpu_fp32`; a `tt` startup failure exits non-zero, with no CPU fallback |
| `RAD_DINO_PROFILE` | `fast` | `fast` or `accurate` |
| `RAD_DINO_WARMUP` | `1` | `0` skips the warm-up call on the shipped sample |
| `RAD_DINO_WEIGHTS_DIR` | unset | local `model.safetensors` (or its directory) instead of the HF download |
| `TT_MODEL_WEIGHTS_REVISION`, `TT_WEIGHTS_REVISION` | the pinned commit | weights revision |
| `TT_DEVICE_ID` | `0` | the chip to open |
| `TT_MESH_SHAPE` | `1x1` | anything other than one chip is refused at startup |
| `TT_DISPATCH_CORE_TYPE` | `eth` under the simulator (`TT_METAL_SIMULATOR` set), else `auto` | `auto`: ETH dispatch when the tt-metal tree has the Blackhole ETH-dispatch patch, else worker dispatch with a warning (the pinned `18b718f8` has no such patch, so a p150 opens with worker dispatch and an 11x10 grid); `eth` or `worker` force one. The first thing to change if the device fails to open at bring-up. `/info` `device.dispatch` and `device.grid` report what was used |

## 4. Caveats

- The `tt` backend ran on the p150a of the test PC; `docs/PERFORMANCE.md` has the speed.
- Batch 1: one lock serialises the model calls, one image per request, one chip.
- The pneumonia probe is a linear probe fit on 600 pediatric images of one dataset; it is not a pneumonia detector.
- `tt-model package --container` and `container_smoke.sh` need amd64 and Docker. The v0.3.0 package was built and
  published that way; 0.3.1 has no new image.
