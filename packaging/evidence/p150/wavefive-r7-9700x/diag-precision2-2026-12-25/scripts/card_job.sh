#!/bin/bash
# Run under: flock -n -E 75 ~/.p150.lock timeout -k 30 2400 nice -n 10 bash card_job.sh
J=$(cd "$(dirname "$0")" && pwd)
source "$J/env.sh"
cd "$J"
step() { echo "=== $(date +%T) $1"; }
step "tt-metal $(git -C ~/tt-metal rev-parse --short=12 HEAD); trees: $(for t in base A B1 B2; do echo -n "$t=$(git -C trees/$t rev-parse --short HEAD) "; done)"
df -BG / | tail -1
step "dev_diag (levers, stagewise, iso) on the base tree"
PYTHONPATH="$J/trees/base/code" python dev_diag.py "$J/trees/base" "$J/dev_diag.npz" "$J/cpu_diag.npz.gold.npy" \
  ~/jobs/fix-raddino-prereg-TID1/bc/new/rad-dino-p150/eval/cache/v2-fresh-2026-12-25 10 || echo "FAILED dev_diag"
for t in base A B1 B2; do
  step "arm_check $t"
  PYTHONPATH="$J/trees/$t/code" python arm_check.py "$J/trees/$t" "$J/cpu_diag.npz.gold.npy" "$J/arm_$t.npz" || echo "FAILED arm_check $t"
done
for t in A B2; do
  for p in fast accurate; do
    step "trace == eager $t $p"
    (cd "$J/trees/$t" && PYTHONPATH="$J/trees/$t/code" RAD_DINO_TRACE_PROFILE=$p RAD_DINO_TRACE_OUT="$J/trace_${t}_$p.json" \
      python -m pytest -p no:cacheprovider -q code/tt_rad_dino/tests/test_trace_device.py 2>&1 | tail -3)
  done
done
step done
echo CARD_DONE
