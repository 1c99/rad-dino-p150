# Speed of 0.3.0 against 0.2.2 (p150a, 2026-12-26)

**Not used by the README, the card or `docs/PERFORMANCE.md`.** This run had other jobs on the test PC (1-minute load
average 3.0 to 18.2); the published figures are from `../speed-v030-quiet-2026-12-26/`. It is kept as a raw record.

`speed.sh`: 4 rounds, order 0.2.2 then 0.3.0 in odd rounds and the reverse in even rounds, both profiles, one process
per run of `code/scripts/bench.py --speed-table` (N=50 after 5 warm-up calls). `old` is the released 0.2.2 and `new` is
0.3.0. The rule, fixed before the first run: a published figure is the median over the 4 rounds. `summary.json` holds
the medians and every run's value, `runs.log` the load average before and after each run. The host rows
(`model_call`, `served_predict`) were taken under load; the README and the model card publish only the
trace-replay row, and these are kept as the raw record. The commit id of `new` in
`runs.log` is a working commit; its `code/` tree is `d25e8dbe`, with the runtime files of tree `8e2b6fc` (`../identity-v030-2026-12-26/runtime_code.sha256`).
