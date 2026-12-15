#!/usr/bin/env bash
# First hour on a real p150: device tests, the speed table, the server smoke. Everything lands in
# $OUT (default packaging/evidence/p150/wavefive-r7-9700x/) as <step>.log + <step>.log.exit (+ JSON), then the card's speed rows are rewritten.
#
#   packaging/p150_first_hour.sh                 # all steps; PY=python3 PORT=20101 ITERS=50 WARMUP=5 by default
#   STEPS="trace speed" packaging/p150_first_hour.sh
#
# Needs: tt-metal v0.81.0-rc1 (18b718f8) with ttnn importable, one p150 visible, the RAD-DINO weights (HF cache or
# RAD_DINO_WEIGHTS), RAD_DINO_DATA for the e2e device tests. Fast dispatch: TT_METAL_SLOW_DISPATCH_MODE is unset
# here, because slow dispatch refuses trace capture. Dispatch cores: TT_DISPATCH_CORE_TYPE (auto = worker on the
# stock tree, 11 x 10 grid).
#
# Steps, in order (a later step runs even when an earlier one failed; the summary lists every exit code):
#   env     ttnn / tt-metal facts (no hostname; home paths as ~) -> env.json
#   trace   test_trace_device.py, full 12 blocks: traced == untraced bitwise -> trace_equal.json
#   device  every other device test (pytest -m device) -> device_tests.log
#   speed   bench.py --speed-table (trace replay, model() call, served /predict on $PORT) -> speed_table.json
#   smoke   uvicorn on $PORT + server/smoke_test.py --expect-backend tt -> server_smoke.json
#   card    packaging/speed_table.py --write-card (tt-model.yaml rows from speed_table.json)
#
# If `trace` fails in end_trace_capture with an allocator error, raise RAD_DINO_TRACE_REGION_SIZE (bytes; default
# 32 MiB, code/tt_rad_dino/tt/trace.py) and rerun STEPS="trace speed card".
set -u
cd "$(dirname "$0")/.." || exit 2
OUT=${OUT:-packaging/evidence/p150/wavefive-r7-9700x}
mkdir -p "$OUT"
PY=${PY:-python3} PORT=${PORT:-20101} ITERS=${ITERS:-50} WARMUP=${WARMUP:-5}
STEPS=${STEPS:-"env trace device speed smoke card"}
[ "$PORT" = 20000 ] && { echo "PORT 20000 is the shared serving port; use a private one"; exit 2; }
unset TT_METAL_SLOW_DISPATCH_MODE TT_METAL_SIMULATOR
export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_DISABLE_TELEMETRY=1

step() {  # step <name> <command...>
  local name=$1; shift
  echo "== $name: $*"
  "$@" > "$OUT/$name.log" 2>&1
  echo $? > "$OUT/$name.log.exit"
  echo "   exit $(cat "$OUT/$name.log.exit")  ($OUT/$name.log)"
}

env_json() {
  "$PY" - <<'EOF' > "$OUT/env.json"
import json, os, platform, subprocess, time
import ttnn
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e: return f"error: {e}"
home = os.path.expanduser("~")
def scrub(v): return v.replace(home, "~") if isinstance(v, str) else v
print(json.dumps({k: scrub(v) for k, v in {"recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "python": platform.python_version(), "ttnn": getattr(ttnn, "__version__", None),
                  "tt_metal_home": os.environ.get("TT_METAL_HOME"),
                  "tt_metal_rev": sh('git -C "${TT_METAL_HOME:-.}" rev-parse HEAD'), "repo_rev": sh("git rev-parse HEAD"),
                  "tt_smi": sh("tt-smi -ls 2>&1 | head -40"), "nvidia_smi": sh("nvidia-smi -L 2>&1")}.items()}, indent=1))
EOF
}

smoke() {
  RAD_DINO_BACKEND=tt RAD_DINO_PROFILE=fast RAD_DINO_WARMUP=1 "$PY" -m uvicorn --host 127.0.0.1 --port "$PORT" \
    --lifespan on tt_rad_dino.server.app:app > "$OUT/server_smoke.server.log" 2>&1 &
  local s=$!
  "$PY" code/tt_rad_dino/server/smoke_test.py --url "http://127.0.0.1:$PORT" --wait 1800 --expect-backend tt \
    --profile fast --out "$OUT/server_smoke.json"
  local r=$?
  kill -TERM "$s"; wait "$s"
  return $r
}

gpu_flag=""
command -v nvidia-smi > /dev/null 2>&1 && gpu_flag="--compare-gpu"
for s in $STEPS; do
  case $s in
    env)    step env env_json ;;
    trace)  step trace env RAD_DINO_TRACE_OUT="$OUT/trace_equal.json" \
              "$PY" -m pytest -q -s -p no:cacheprovider code/tt_rad_dino/tests/test_trace_device.py ;;
    device) step device_tests "$PY" -m pytest -q -p no:cacheprovider -m device code/tt_rad_dino/tests \
              --deselect code/tt_rad_dino/tests/test_trace_device.py::test_traced_equals_untraced_bitwise ;;
    speed)  step speed_table "$PY" code/scripts/bench.py --backend tt --profile fast --speed-table --iters "$ITERS" \
              --warmup "$WARMUP" --port "$PORT" --out "$OUT/speed_table.json" $gpu_flag ;;
    smoke)  step server_smoke smoke ;;
    card)   step card "$PY" packaging/speed_table.py --table "$OUT/speed_table.json" --write-card ;;
    *)      echo "unknown step $s"; exit 2 ;;
  esac
done
echo "== summary ($OUT)"
for f in "$OUT"/*.log.exit; do printf '%-28s exit %s\n' "$(basename "$f" .log.exit)" "$(cat "$f")"; done
