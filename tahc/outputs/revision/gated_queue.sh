#!/usr/bin/env bash
# Revision R2: test NLL + main-case eval for the Kaggle-trained gate-width runs (gated1, gated4).
# Waits for local_queue.sh to finish so the GPU is not shared three ways. Resumable.
set -u
PY=E:/music/.venv/Scripts/python.exe
T=E:/music/tahc
W=C:/tahc_work
export PYTHONPATH=$T/src
cd $T
log() { echo "[$(date '+%F %T')] $*"; }
until grep -q "LOCAL QUEUE DONE" $W/local_queue.log; do sleep 120; done
for v in gated1 gated4; do for s in 0 1 2; do
  r=transformer_${v}_s$s
  [ -f $W/nll/$r.json ] || { log "nll $r"; $PY scripts/eval_nll.py --run $r --runs_dir $W/runs --data $W/dataset --out $W/nll; }
  [ -f $W/eval/$r/pieces.csv ] || { log "eval $r"; $PY scripts/run_eval.py --run $r --runs_dir $W/runs --out $W/eval; }
done; done
log "GATED QUEUE DONE"
