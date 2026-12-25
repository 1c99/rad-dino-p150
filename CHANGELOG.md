# Changelog

All notable changes to rad-dino-p150 are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Docs wording only: the machine the numbers were measured on is now called "the test PC". No code, number or link changed.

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
