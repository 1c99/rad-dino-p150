# rad-dino-p150: re-run of the frozen clean-room v2 check on the fixed code (written before the run)

- Code under test: `fdf58db70e8c42fd9ba7e94f2149b03d6fffb98d` (dev main). This note is the only change on top of it.
- Gate file: tt-med GATES_V2_PREREG.md, sha256 `0c31c02723c235c715cc08d68c0540bd0c048b1862d6a9bab32d6a7d5c390d96`.
- Gate code (vendored): gates_v2.py sha256 `d24bfcb7492dcae05cf6509e0253b5e4154e28b76058a631e17f24635ff026cf`.
- Runner: code/scripts/cleanroom_v2.py sha256 `f6131221a2ef8b99c4e635c7ec5b5de6bea187bf1e7dc2da1c5c7f5704efc819`; adapter cleanroom_v2_port.py sha256 `35d6ba11bd7244af195895ad8c4d30886cd0a5f839ccf1cdb38fb2e0528200d4`.
- References: the fp32 and bf16 CPU files of eval/v2/reference_manifest.v2.json, sha256 `e5603faaf3cebd0af3946adb51d973a36bdd8daf83384fd7f0867534cb2ff4b8`, copied unchanged into this worktree's eval/cache/v2. They are not recomputed.
- Sample set: every split of the adapter (sample, gate, heldout), every metric row, both profiles (fast, accurate).
- Host: the test PC, p150a, tt-metal 18b718f8.
- Command (from the worktree root, tt-metal python env):
  `PYTHONPATH=code HF_HUB_OFFLINE=1 flock -n ~/.p150.lock nice -n 10 timeout 3600 python code/scripts/cleanroom_v2.py device`
- Run once. The result is recorded as it comes out. The result on record, FAIL, 16 of 18 rows (2026-12-15, port commit b838464), stays on record and is not edited.
  Only a crash before scoring may be retried, once, after an environment fix, and is logged.
- These samples are not held out from the fix work: the failing rows on record were the target of the root-cause
  analysis. The fix was chosen on separate fresh pre-registered samples. This run measures the new code against
  the frozen rule; it selects nothing.

## Correction before any device run

The dataset variable for the command above is `RAD_DINO_DATA=~/data/rad-dino-p150` (it replaces any dataset variable written there). With it, a
CPU-only preflight found every split's inputs equal to the manifest's inputs and every reference file equal to its
manifest sha256. No device run had happened.
