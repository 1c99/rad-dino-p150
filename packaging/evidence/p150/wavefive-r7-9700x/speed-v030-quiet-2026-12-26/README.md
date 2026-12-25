# Speed of 0.3.0 against 0.2.2, quiet host (p150a, 2026-12-26)

`quiet.sh`: 4 pairs, order 0.2.2 then 0.3.0 in odd pairs and the reverse in even pairs, both profiles, one process per
block of `code/scripts/bench.py --speed-table` (N=50 after 5 warm-up calls). `old` is the released 0.2.2 and `new` is
0.3.0. `blocks.tsv` holds the load before, after and the highest sample of each block. A block that rose above 3, or saw
an image build, test run or compile, was repeated once: its first try is `*.marked.json` and is not used. The rule, fixed
before the first block: all three rows are published, each the median over the 4 pairs. `summary.json` holds the medians
and every used value. The commit id of `new` in `blocks.tsv` is a working commit; the runs were made on
`code/` tree `8e2b6fc` (`code_tree`); the only later change under `code/` is the name of one metadata key served by `/info` (and its test).
