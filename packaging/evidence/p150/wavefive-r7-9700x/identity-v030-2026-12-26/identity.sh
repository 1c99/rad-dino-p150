#!/usr/bin/env bash
# Run under: flock -n -E 75 ~/.p150.lock timeout -k 30 880 nice -n 10 bash identity.sh
set -u
J=$(cd "$(dirname "$0")" && pwd); source "$J/env.sh"; mkdir -p "$J/out"; cd /tmp
for t in dev new; do
  T=$J/trees/rad-dino-p150.$t
  PYTHONPATH=$T/code python ~/ports/tt-med-common/tools/bitcheck.py "$T" --out "$J/out/bitcheck.$t.json" > "$J/out/bitcheck.$t.log" 2>&1 || echo "FAILED bitcheck $t"
  PYTHONPATH=$T/code python "$J/image_hashes.py" "$T" "$J/out/images.$t.json" "$J/trees/rad-dino-p150.dev" > "$J/out/images.$t.log" 2>&1 || echo "FAILED images $t"
  tail -n 1 "$J/out/images.$t.log"
done
for t in old dev010; do
  T=$J/trees/rad-dino-p150.$t
  PYTHONPATH=$T/code python "$J/image_hashes.py" "$T" "$J/out/images.$t.json" "$J/trees/rad-dino-p150.dev" > "$J/out/images.$t.log" 2>&1 || echo "FAILED images $t"
  tail -n 1 "$J/out/images.$t.log"
done
python - "$J/out" <<'PY'
import json, sys
o = sys.argv[1]
def flat(d, p=""):
    if isinstance(d, dict):
        r = {}
        for k, v in d.items():
            if p == "" and k == "run":
                continue
            r.update(flat(v, f"{p}{k}|"))
        return r
    return {p: d}
for name, x, y in (("bitcheck", "dev", "new"), ("images", "dev", "new"), ("images", "dev010", "old")):
    a, b = (flat(json.load(open(f"{o}/{name}.{t}.json"))) for t in (x, y))
    diff = [k for k in a.keys() | b.keys() if a.get(k) != b.get(k)]
    print(f"{name}: {len(a)} {x}, {len(b)} {y}, {len(diff)} differ", diff[:5])
PY
echo IDENTITY_DONE
