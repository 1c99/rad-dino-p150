# Changelog

All notable changes to rad-dino-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.1] - 2026-12-31

### Added

- docs: NOTICE now carries tt-metal's NOTICE lines and the adapted files' copyright lines (Apache-2.0 section 4(d)).
- 2026-12-27: `docs/ENGINEERING.md`, what changed up to 0.3.0 and why. No code change.
  - Accuracy: the first verdict of check v2 is **FAIL** 16/18 (2026-12-15). Fixes: bf16 block weights in `fast`; fp32 residual
    stream and final LayerNorm in both profiles. A first fresh check of the `fast` weight
    change alone (2026-12-24): `fast` 59/60, the unchanged `accurate` 59/60. Fresh check (2026-12-25): 60/60 rows per
    profile. Re-measured on the fixed code with the original frozen check (2026-12-26): PASS 18/18, not a held-out test.
  - Speed: 0.3.0 is slower than 0.2.2. Served `POST /predict`, p50: 28.0 to 29.9 ms (`fast`), 28.4 to 29.8 ms (`accurate`).

### Changed

- `__version__` in `code/tt_rad_dino/__init__.py` is 0.3.1, equal to the release tag. It is the only file under `code/`
  that changes. The container image
  was not rebuilt; it was built from v0.3.0 and reports 0.3.0.

### Fixed

- `SERVING.md`: the `cpu_fp32` smoke test reads `cxr_normal.reference.json`, which this release does not ship, so the steps
  as written stopped with `FileNotFoundError`. Section 1.1 now creates the file first with `code/scripts/make_samples.py`.
  Both forms were run on 2026-12-31 on the test PC's CPU: without the step the error, with it `PASS`.
- `SERVING.md`: `model.safetensors` is 346 MB (346,345,912 bytes), not 347 MB.
- `SERVING.md`: it said the container build, smoke and publish steps had not been run. The v0.3.0 package was built and
  published.

## [0.3.0] - 2026-12-26

Both profiles give different outputs from 0.2.2.

### Changed

- Both profiles carry the residual stream and the final LayerNorm (weight, bias and output) in fp32. Every matmul still
  reads bf16.
- `fast` keeps bf16 block weights and runs the matmuls at HiFi4 (before: bfloat8_b and HiFi3). It now differs from
  `accurate` only in the attention fidelity (HiFi2).
- `profile_row` (served in `/info`) has two new keys, `residual` and `final_norm`, and its `activations` key is renamed
  `block_activations`: the bf16 matmul inputs inside the blocks. The residual stream and the final LayerNorm are fp32.
  The accuracy, identity and speed runs ran before this rename, which changes no computation.
- The speed table is measured again on a quiet host, for both profiles ([docs/PERFORMANCE.md](docs/PERFORMANCE.md)).
  0.3.0 is slower than 0.2.2 on every row (p50, 0.2.2 to 0.3.0): encoder trace replay 13.1 to 14.3 ms (`fast`) and 13.8 to 14.7 ms (`accurate`), Python `model(jpeg)` call 25.6 to 27.6 ms (`fast`) and 26.4 to 27.5 ms (`accurate`), served `POST /predict` 28.0 to 29.9 ms (`fast`) and 28.4 to 29.8 ms (`accurate`).
- The accuracy check v2 result of 2026-12-15, **FAIL** 16/18, stays first on record. The same frozen check, re-run once on
  the fixed code (2026-12-26): **PASS** 18/18 rows. It is a re-measurement, not a held-out test, and it ran on development
  commit `fdf58db` (`packaging/evidence/p150/wavefive-r7-9700x/g1-frozen-v2-rerun-2026-12-26/`).
- Docs call the machine the numbers were measured on "the test PC".

### Fixed

- `fast`: bfloat8_b shares one exponent per 16 output columns, where the folded LayerScale factors differ widely, so
  columns were lost and the accuracy check v2 failed `fast` on the CLS embedding (2026-12-15).
- On a second pre-registered sample of 16 fresh images, both profiles pass all 60 rows of the accuracy check v2 rule
  (2026-12-25). The check of 2026-12-15 (FAIL, 16 of 18 rows) stays first on record; its one re-run is listed under Changed
  ([docs/ACCURACY.md](docs/ACCURACY.md)).

### Added

- The two pre-registrations (in their result folders), their samples
  and reference manifests under `eval/v2/`, their runners (`code/scripts/v2_fresh.py`, `v2_fresh2.py`), results and
  diagnosis under `packaging/evidence/p150/wavefive-r7-9700x/`.

## [0.2.2] - 2026-12-20

### Changed

- `tt-model.yaml` pins `torch==2.11.0` (CPU wheel) in `runtime.packages` and checks it in `verify`, as the test PC's
  reference environment and tt-metal `18b718f8` do.
- CI installs `torch==2.11.0` and `torchvision==0.26.0` (CPU wheels), the versions of the test PC's reference
  environment and tt-metal `18b718f8`, instead of the newest wheels.

### Fixed

- Model card `related`: it links every other 1c99 package published on the Hugging Face Hub (`gr00t-h-p150`,
  `cosmos-h-dreams-p150`, `nnunet-resenc-p150`, `midnight-p150`, `totalsegmentator-p150` and
  `fast-foundationstereo-p150`) and no unpublished one.
- Model card, speed section: it named `packaging/evidence/p150/wavefive-r7-9700x/` and `docs/PERFORMANCE.md` as plain
  paths, which the Hugging Face package does not ship. Both are now GitHub URLs.

## [0.2.1] - 2026-12-17

### Removed

- Not listed in the 0.2.0 entry: 0.2.0 stopped shipping the development evidence of 0.1.0 under `packaging/evidence/`
  (device test logs, per-stage and end-to-end PCC records, gate checks, served smoke tests, earlier runs). The release
  ships the speed files its docs read and the accuracy check v2 evidence.

### Fixed

- README and model card: they said `docs/PERFORMANCE.md` gives every speed row with its N, p90 and evidence file,
  which not every page does; they now say it gives every speed row and how it was measured.

## [0.2.0] - 2026-12-17

### Added

- `packaging/ci/suite.yaml`: the device suite, the device-test failures the card lists, and the card speed rows, for
  `tt-med ci-device` and `tt-med bench`. `packaging/ci/bench_baseline.json`: those speed rows from the test PC
  evidence, the baseline for the 15% regression check.
- Accuracy check v2 results from the test PC's p150a: every row with its numbers in
  [docs/ACCURACY.md](docs/ACCURACY.md), the evidence in `packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/` and
  the reference manifest `eval/v2/reference_manifest.v2.json`.
- The bit-identity record of the code changed after the accuracy run:
  `packaging/evidence/p150/wavefive-r7-9700x/bitcheck/`.
- An opt-in device patch embedding (`RAD_DINO_PATCH_EMBED=device`), off by default; its card results are in
  `docs/DEVICE_PATCH_EMBED_TEST.md`.

### Changed

- The ViT block, device open and dispatch selection, trace capture and replay, metrics, gate checks with the
  never-loosen rule, server request hardening and bench timing now come from tt-med-common 0.1.0, carried as a pinned
  copy under `code/tt_rad_dino/_vendor/` and checked by `tests/test_vendored_common.py`. Re-run on the test PC's p150a on
  2026-12-15: all 156 device outputs hashed before and after the change are bit-identical
  (`packaging/evidence/p150/wavefive-r7-9700x/tt-med-common-0.1.0/`).
- The README's Validation section is now an Accuracy section, and `docs/VALIDATION.md` points to `docs/ACCURACY.md`.
- The vendored tt-med-common is now 0.3.0, and the host weight layout comes from its `vit_weights`.
- `code/scripts/container_smoke.sh` rewritten, with a host test.

## [0.1.0] - 2026-12-15

### Added

- First public release of RAD-DINO on Tenstorrent p150a.
- The TTNN port for one Tenstorrent p150a (`tt` backend) and the fp32 CPU reference (`cpu_fp32` backend), in
  the `fast` and `accurate` precision profiles.
- The Python API ([PYTHON.md](PYTHON.md)) and the FastAPI server ([SERVING.md](SERVING.md)).
- Speed on the p150a, read from the committed evidence ([docs/PERFORMANCE.md](docs/PERFORMANCE.md)), and the
  validation status ([docs/VALIDATION.md](docs/VALIDATION.md)): accuracy validation in progress, results in v0.2.
- `LICENSE` (Apache-2.0), `NOTICE`, `CONTRIBUTING.md`, `SECURITY.md` and a CI workflow that runs ruff and the
  host tests.
