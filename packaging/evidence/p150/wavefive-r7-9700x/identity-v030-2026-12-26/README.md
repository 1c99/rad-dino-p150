# Identity of the release code's outputs with the scored code (p150a, 2026-12-26)

`identity.sh` ran on the p150a that scored the fresh checks (`compare.txt` is its summary):

- `bitcheck`: every stage of the two shipped samples and the traced output, both profiles, hashed by tt-med-common
  `tools/bitcheck.py`; the scored development code (`dev`) against the release code as it stood at the run (`new`, `code/` tree `d25e8dbe` (working commit `a043e7d`)).
- `images dev / new`: CLS embedding, patch tokens and probe logit of the 32 images of both fresh samples, both
  profiles (`image_hashes.py`), the same two trees.
- `images dev010 / old`: the same, the development code of the 0.1.0 precision settings used by the fresh checks
  (`fast_0.1.0`) against the released 0.2.2.

The development history is not public. `runtime_code.sha256` lists every `.py` and kernel file of `code/tt_rad_dino/` (tests aside)
and `code/scripts/bench.py` as measured; they were measured on `code/` tree `d25e8dbe` (working commit `a043e7d`). The result carries over to this release: its runtime files are identical to those of `code/` tree `8e2b6fc` (the two trees differ only in two docs, the two `v2_fresh*.py` check scripts and their tests), and the only later change under `code/` is the name of one metadata key served by `/info` (and its test).
