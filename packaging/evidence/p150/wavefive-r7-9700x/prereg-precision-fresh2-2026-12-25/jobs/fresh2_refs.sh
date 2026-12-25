#!/bin/bash
# setsid nohup bash fresh2_refs.sh > fresh2_refs.log 2>&1 < /dev/null &   (refs.running is touched by the caller)
J=$(cd "$(dirname "$0")" && pwd)
source "$J/env.sh"
cd "$J/fresh2/head"
date; df -BG / | tail -1
systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 nice -n 10 timeout 3600 \
  env PYTHONPATH="$J/fresh2/head/code" python code/scripts/v2_fresh2.py refs
echo "REFS_EXIT $?"
date
rm -f "$J/refs.running"
