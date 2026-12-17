# Bit-identity check of the code change after the accuracy check v2 (WAVEFIVE p150a, 2026-12-17)

The accuracy check v2 result in `../cleanroom-v2/results.json` was measured at commit `b838464`. Later, the host weight
layout of this port moved to the shared `tt_med_common.vit_weights` (tt-med-common 0.3.0), in commit `c5c74d3`.
This folder shows that the change does not move a single output bit on the card.

- `rad-dino-p150.old.json`: sha256 of every device output, both profiles, at the baseline `408adb8` (80 outputs per
  profile). Between `b838464` and `408adb8` only docs and tests changed, no model code.
- `rad-dino-p150.new.json`: the same outputs at `c5c74d3`, after the change. Both trees were clean (`"dirty": false`).
- The two files are equal except for the `run` field (the commit): `BIT-IDENTICAL` in `run.log`.
- Tool: `tools/bitcheck.py` of tt-med-common. Script: `run.sh`. Same card, same tt-metal `18b718f8`, same day.
- `c5c74d3` also adds an opt-in device patch embed (`RAD_DINO_PATCH_EMBED=device`). It is off by default and was not
  kept (`docs/DEVICE_PATCH_EMBED_TEST.md`); the bit check runs the default host path.

So the accuracy check v2 result also holds for the code after `c5c74d3`. The one commit after it changes only docs.

The commit hashes here are from the development history, which is not public, so they cannot be looked up in the
public repository. `../cleanroom-v2/results.json` records the commit of the accuracy run, `*.old.json` and
`*.new.json` record the two commits of this check, and `build_info.json` records the sha256 of the `code/` folder a
release ships.
