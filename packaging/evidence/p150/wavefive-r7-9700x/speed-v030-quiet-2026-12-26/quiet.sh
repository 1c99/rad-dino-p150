#!/usr/bin/env bash
# quiet.sh: 4 pairs x 2 profiles x 2 arms (old = 0.2.2 at fee59dc, new = 0.3.0), order old,new in odd pairs and new,old
# in even pairs; one process per block, code/scripts/bench.py --speed-table (N=50 after 5 warm-up calls). Before each
# block: 1-minute load < 2.5, no image build / test run / compile, card lock free. The load is sampled every 5 s during the
# block; a block that rises above 3 or sees such a job is marked and repeated once, and the repeat is used as measured.
# Rule fixed before the first run: all three rows of the table are published, each the median over the 4 pairs.
set -u
J=$(cd "$(dirname "$0")" && pwd); source "$J/env.sh"; Q=$J/quiet; mkdir -p "$Q"
heavy='docker build|docker-buildx|buildx build|tt-model (-v )?package|pytest|uv pip install|ninja|cc1plus|clang'
l1() { cut -d' ' -f1 /proc/loadavg; }
run_block() {  # <pair> <profile> <arm> <try>
  local n=$Q/r$1.$2.$3.try$4 T=$J/trees/rad-dino-p150.old
  [ $3 = new ] && T=$J/trees/rad-dino-p150.rel
  until awk -v l="$(l1)" 'BEGIN{exit !(l<2.5)}' && ! pgrep -f "$heavy" > /dev/null && flock -n ~/.p150.lock true; do sleep 15; done
  local before=$(l1) w=$(systemctl --user is-active world-bf16) start=$(date +%FT%T%z) other=0 rc=0
  local head=$(git -C $T rev-parse --short HEAD) tree=$(git -C $T rev-parse HEAD:code)
  (cd /tmp && PYTHONPATH=$T/code flock -n -E 75 ~/.p150.lock timeout -k 30 780 nice -n 10 python "$T/code/scripts/bench.py" \
    --backend tt --profile $2 --speed-table --iters 50 --warmup 5 --port 20187 --out "$n.json") > "$n.log" 2>&1 &
  local pid=$! max=$before
  while kill -0 $pid 2>/dev/null; do
    max=$(awk -v a="$max" -v b="$(l1)" 'BEGIN{print (b>a)?b:a}'); pgrep -f "$heavy" > /dev/null && other=1; sleep 5
  done
  wait $pid; rc=$?
  [ $rc = 75 ] && { sleep 60; run_block "$@"; return; }
  local after=$(l1); max=$(awk -v a="$max" -v b="$after" 'BEGIN{print (b>a)?b:a}')
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' $1 $2 $3 $4 $start $before $after $max $w $other $rc $head $tree >> "$Q/blocks.tsv"
  [ $rc = 0 ] || { echo "QUIET-FAILED $* rc=$rc"; tail -20 "$n.log"; exit 1; }
  MARK=$(awk -v m="$max" -v o="$other" 'BEGIN{print (m>3 || o==1)?1:0}')
}
printf 'pair\tprofile\tarm\ttry\tstart\tload1_before\tload1_after\tload1_max\tworld_bf16\tother_job_seen\trc\thead\tcode_tree\n' > "$Q/blocks.tsv"
for pair in 1 2 3 4; do for p in fast accurate; do
  if [ $((pair % 2)) = 1 ]; then order="old new"; else order="new old"; fi
  for arm in $order; do run_block $pair $p $arm 1; [ $MARK = 0 ] || run_block $pair $p $arm 2; done
done; done
echo QUIET-DONE
