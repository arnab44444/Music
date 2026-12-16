#!/usr/bin/env bash
# R8: confirmation-case evaluations for btc, btcend, gated1, gated4 (seeds 0-2). Resumable.
set -u
PY=E:/music/.venv/Scripts/python.exe
T=E:/music/tahc
W=C:/tahc_work
export PYTHONPATH=$T/src
cd $T
log() { echo "[$(date '+%F %T')] $*"; }
for v in btcend btc gated1 gated4; do
  case $v in btc) RD=$T/outputs/runs;; *) RD=$W/runs;; esac
  for s in 0 1 2; do
    r=transformer_${v}_s$s
    [ -f $W/eval_confirm/$r/pieces.csv ] || { log "confirm $r"; $PY scripts/run_eval.py --run $r --runs_dir $RD --cases cases_confirm.pkl --out $W/eval_confirm || log "EVAL FAILED $r"; }
  done
done
log "CONFIRM QUEUE DONE"
