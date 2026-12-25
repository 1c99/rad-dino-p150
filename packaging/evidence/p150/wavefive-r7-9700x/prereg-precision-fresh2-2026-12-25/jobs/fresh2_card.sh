#!/bin/bash
# Run under: flock -n -E 75 ~/.p150.lock timeout -k 30 3600 nice -n 10 bash fresh2_card.sh
# docs/PREREG_PRECISION_FRESH2.md section 4 steps 2 and 3 (score once, CPU), then the secondary checks of section 7.
J=$(cd "$(dirname "$0")" && pwd)
source "$J/env.sh"
export RAD_DINO_GOLDENS=$HOME/data/rad-dino-p150/goldens_mac
H="$J/fresh2/head" B0="$J/fresh2/base0" B1="$J/fresh2/base1" O="$J/fresh2/out"
mkdir -p "$O"
step() { echo "=== $(date +%T) $1"; }
step "tt-metal $(git -C ~/tt-metal rev-parse --short=12 HEAD); head $(git -C "$H" rev-parse --short HEAD) code $(git -C "$H" rev-parse --short HEAD:code); base1 $(git -C "$B1" rev-parse --short HEAD); base0 $(git -C "$B0" rev-parse --short HEAD)"
df -BG / | tail -1
cd "$J"
ok=0
run() { step "v2 fresh2 device $2"; PYTHONPATH="$1/code" python "$H/code/scripts/v2_fresh2.py" device --tree "$1" --tag "$2" && ok=$((ok + 1)) || echo "FAILED $2"; }
run "$B0" fast_0.1.0
run "$B1" fast_base
run "$B1" accurate_base
run "$H" fast
run "$H" accurate
echo "DEVICE_V2_DONE $ok/5"
cd "$H"
export PYTHONPATH="$H/code"
if [ "$ok" -eq 5 ]; then
  step "score (once)"
  python code/scripts/v2_fresh2.py score > "$O/score.log" 2>&1; echo "SCORE_EXIT $?"
  head -6 "$O/score.log"
else
  echo "NOT SCORED: $ok/5 device tags"
fi
step "secondary: v1 stage gates, all cases"
python -m pytest -p no:cacheprovider -q code/tt_rad_dino/tests/test_pcc_device.py 2>&1 | tail -15
for p in fast accurate; do
  step "secondary: trace == eager, $p"
  RAD_DINO_TRACE_PROFILE=$p RAD_DINO_TRACE_OUT="$O/trace_equal.$p.json" python -m pytest -p no:cacheprovider -q code/tt_rad_dino/tests/test_trace_device.py 2>&1 | tail -3
done
step "secondary: v1 e2e, every split, both profiles"
RAD_DINO_E2E_OUT="$O/e2e" python -m pytest -p no:cacheprovider -q code/tt_rad_dino/tests/test_e2e_device.py 2>&1 | tail -10
step "secondary done"
df -BG / | tail -1
echo FRESH2_DONE
