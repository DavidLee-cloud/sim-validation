#!/usr/bin/env bash
# CSI500 pool: five models x seeds 0-19 in 3 processes, results saved to this branch every 20 minutes.
# Safe to re-run after a container restart: finished seeds are restored from the branch and skipped.
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"; PY=~/ext/.venv-qlib/bin/python; RUNS=~/ext/runs; LOG=~/ext/logs
DST="$REPO/results/external/csi500_seeds"
export MLFLOW_ALLOW_FILE_STORE=true MLFLOW_DISABLE_TELEMETRY=true
mkdir -p "$RUNS" "$LOG" "$DST"
for d in "$DST"/csi500_*/; do [ -d "$d" ] && mkdir -p "$RUNS/$(basename "$d")" && cp -n "$d"* "$RUNS/$(basename "$d")/"; done
one() { "$PY" "$REPO/external/run_seeds.py" --model "csi500_$1" --seeds "$2" >> "$LOG/csi500_$1_$2.log" 2>&1; }
# r <model> <first> <last> <chunk>: a new process every <chunk> seeds (memory grows with each run); up to 3 tries per chunk
r() {
  local s e t
  for ((s=$2; s<=$3; s+=$4)); do
    e=$((s+$4-1)); ((e>$3)) && e=$3
    for t in 1 2 3; do one "$1" "$s-$e" && break; echo "FAILED try $t: $1 $s-$e $(date)" >> "$LOG/csi500_status.log"; sleep 30; done
  done
}
save() {
  for m in lgb mlp gru lstm alstm; do
    for j in "$RUNS/csi500_$m"/seed_[0-9][0-9].json; do
      [ -e "$j" ] || continue
      mkdir -p "$DST/csi500_$m"; cp "$j" "${j%.json}_daily.csv.gz" "$DST/csi500_$m/"
    done
  done
  cd "$REPO" && git add results/external/csi500_seeds
  git diff --cached --quiet -- results/external/csi500_seeds || git commit -q -m "CSI500 seeds: $(ls "$DST"/*/*.json | wc -l)/100 runs

Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_013NpPwcJPKoy2jhifm2HM7R" -- results/external/csi500_seeds
  git push -q origin claude/csi500-seeds || echo "push failed $(date)" >> "$LOG/csi500_status.log"
}
# one compute thread per network process (3 x 4 threads on 4 cores stalls); MLP needs ~6+ GB, so only LSTM runs beside it
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
( r lstm 0 19 5; r gru 0 4 5 ) & a=$!
( sleep 200; r lgb 0 19 3; r mlp 0 19 4
  ( r alstm 0 19 5; r gru 5 9 5 ) & x=$!
  sleep 200; r gru 10 19 5; wait $x ) & b=$!
c=$b
while kill -0 $a 2>/dev/null || kill -0 $b 2>/dev/null || kill -0 $c 2>/dev/null; do sleep 1200; save; done
save; echo "finished $(date)" >> "$LOG/csi500_status.log"
