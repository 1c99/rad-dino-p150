#!/bin/bash
J=$(cd "$(dirname "$0")" && pwd)
source "$J/env.sh"
cd "$J"
export PYTHONPATH="$J/port/code"
date; df -BG / | tail -1
python cpu_diag.py "$J/port" "$J/cpu_diag.npz" 10
echo CPU_EXIT $?
date
