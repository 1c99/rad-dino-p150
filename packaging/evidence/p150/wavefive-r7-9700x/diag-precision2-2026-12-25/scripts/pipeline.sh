#!/bin/bash
# setsid nohup bash pipeline.sh > pipeline.log 2>&1 < /dev/null &
J=$(cd "$(dirname "$0")" && pwd)
cd "$J"
./quiet_ok.sh || exit 1
echo "$(date +%T) cpu_job start"
systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 nice -n 10 timeout 3600 bash cpu_job.sh > cpu_job.log 2>&1
grep -q "CPU_EXIT 0" cpu_job.log || { echo "cpu_job failed"; exit 2; }
for i in $(seq 1 40); do
  if ! ./quiet_ok.sh; then sleep 60; continue; fi
  echo "$(date +%T) card attempt $i"
  flock -n -E 75 ~/.p150.lock timeout -k 30 2400 nice -n 10 bash card_job.sh > card_job.log 2>&1; rc=$?
  [ $rc -ne 75 ] && { echo "$(date +%T) card_job rc=$rc"; break; }
  echo "$(date +%T) p150 lock busy"; sleep 120
done
echo PIPELINE_DONE
