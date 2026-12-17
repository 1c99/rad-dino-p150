#!/bin/bash
source ~/tt-metal/python_env/bin/activate
export TT_METAL_HOME=~/tt-metal TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING HF_HUB_OFFLINE=1
unset TT_METAL_SLOW_DISPATCH_MODE TT_METAL_SIMULATOR RAD_DINO_PATCH_EMBED
declare -A OLD=([rad-dino-p150]=408adb8a5bfb936b4430437095b68b898972ba6b
                [h-optimus-0-p150]=38b5139f31b6469371f86faaddd637aae4e37d92
                [midnight-p150]=dc32526e82702e8858c1af5c537feb273b45e442)
for r in "${!OLD[@]}"; do [ -d ~/bitcheck/old/$r ] || git -C ~/ports/$r worktree add -f --detach ~/bitcheck/old/$r ${OLD[$r]}; done
export HOPTIMUS_DATA=$HOME/data/h-optimus-0-p150
export MIDNIGHT_DATA=$HOME/ports/midnight-p150/data
export RAD_DINO_DATA=$HOME/data/rad-dino-p150
cd ~/ports/tt-med-common
for r in rad-dino-p150 h-optimus-0-p150 midnight-p150; do
  echo "== $r old $(date -Is)"; flock ~/.p150.lock python tools/bitcheck.py ~/bitcheck/old/$r --out ~/bitcheck/$r.old.json || echo "RC_FAIL old $r"
  echo "== $r new $(date -Is)"; flock ~/.p150.lock python tools/bitcheck.py ~/ports/$r      --out ~/bitcheck/$r.new.json || echo "RC_FAIL new $r"
done
python3 - <<"PY"
import json, os
for r in ("rad-dino-p150", "h-optimus-0-p150", "midnight-p150"):
    try:
        a, b = (json.load(open(os.path.expanduser(f"~/bitcheck/{r}.{s}.json"))) for s in ("old", "new"))
    except Exception as e:
        print(r, "MISSING", e); continue
    print(r, "new run:", b["run"])
    a.pop("run"), b.pop("run")
    diff = [f"{p}/{k}" for p in a for k in a[p] if a[p][k] != b.get(p, {}).get(k)]
    print(r, "BIT-IDENTICAL" if a == b else f"DIFFERS: {diff[:10]}", {p: len(a[p]) for p in a})
PY
echo DONE $(date -Is)
