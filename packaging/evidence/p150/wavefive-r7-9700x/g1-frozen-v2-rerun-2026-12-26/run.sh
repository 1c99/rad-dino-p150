#!/usr/bin/env bash
# run.sh <port> <DATA_VAR=path>: one device run of cleanroom_v2.py, only if the card lock is free.
set -u
p=$1; export "$2"
source ~/tt-metal/python_env/bin/activate
export TT_METAL_HOME=~/tt-metal TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING TT_DISPATCH_CORE_TYPE=worker HF_HUB_OFFLINE=1 PYTHONPATH=code PYTHONDONTWRITEBYTECODE=1
cd ~/g1/$p-p150 || exit 90
out=~/g1/out/$p
flock -n -E 75 ~/.p150.lock bash -c "date -u +start=%FT%TZ > $out.meta; nice -n 10 timeout 3600 python code/scripts/cleanroom_v2.py device > $out.device.log 2>&1; echo exit=\$? >> $out.meta; date -u +end=%FT%TZ >> $out.meta"
rc=$?
[ $rc = 75 ] && { echo LOCK_BUSY; exit 75; }
echo code_head=$(git rev-parse HEAD) >> $out.meta
cat $out.meta; tail -30 $out.device.log
