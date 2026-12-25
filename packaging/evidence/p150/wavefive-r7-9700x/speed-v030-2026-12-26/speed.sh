#!/usr/bin/env bash
# speed.sh <round 1..4>: old (public fee59dc, v0.2.2) against new (the staged code), both profiles, the port's own
# `bench.py --speed-table` (N=50 after 5 warm-up, the method of the published table), one process per run, order
# old,new in odd rounds and new,old in even rounds. Run under flock -n ~/.p150.lock with a timeout.
# Rule fixed before the first run: a published figure is the median over the 4 rounds of that row's p50 (and p90).
set -u
J=$(cd "$(dirname "$0")" && pwd); source "$J/env.sh"; mkdir -p "$J/speed"; cd /tmp
r=$1
if [ $((r % 2)) -eq 1 ]; then order="old new"; else order="new old"; fi
for p in fast accurate; do
  for t in $order; do
    T=$J/trees/rad-dino-p150.$t; n=$J/speed/r$r.$p.$t
    l0=$(cut -d' ' -f1-3 /proc/loadavg); t0=$(date +%FT%T%z); rc=0
    PYTHONPATH=$T/code python "$T/code/scripts/bench.py" --backend tt --profile $p --speed-table --iters 50 --warmup 5 \
      --port 20187 --out "$n.json" > "$n.log" 2>&1 || rc=$?
    echo "$t0 round=$r profile=$p tree=$t head=$(git -C $T rev-parse --short HEAD) rc=$rc load_before=[$l0] load_after=[$(cut -d' ' -f1-3 /proc/loadavg)]" | tee -a "$J/speed/runs.log"
    [ $rc = 0 ] || exit 1
  done
done
