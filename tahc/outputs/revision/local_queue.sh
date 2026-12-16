#!/usr/bin/env bash
# Revision queue on the local RTX 3060 (docs/research_design.md, 2026-12-13). Resumable: finished steps are skipped.
set -u
PY=E:/music/.venv/Scripts/python.exe
T=E:/music/tahc
W=C:/tahc_work
export PYTHONPATH=$T/src
cd $T
log() { echo "[$(date '+%F %T')] $*"; }

for s in 0 1 2; do
  r=transformer_btcend_s$s
  if [ ! -f $W/runs/$r/done.json ]; then
    log "train $r"; $PY scripts/train.py --variant btcend --seed $s --steps 20000 --data $W/dataset --out $W/runs || log "TRAIN FAILED $r"
  fi
done
for s in 0 1 2; do
  r=transformer_btcend_s$s
  [ -f $W/nll/$r.json ] || { log "nll $r"; $PY scripts/eval_nll.py --run $r --runs_dir $W/runs --data $W/dataset --out $W/nll; }
  [ -f $W/eval/$r/pieces.csv ] || { log "eval $r"; $PY scripts/run_eval.py --run $r --runs_dir $W/runs --out $W/eval; }
done
# R3b: CFG at w = 1.5 on the main test cases (checkpoints of the original CFG runs on E:)
for s in 0 1 2; do
  r=transformer_lookaheadcfg_s$s
  [ -f $W/eval/${r}_w1.5/pieces.csv ] || { log "eval $r w1.5"; $PY scripts/run_eval.py --run $r --cfg_w 1.5 --out $W/eval; }
done
# R3a: validation grid for seeds 1 and 2
for s in 1 2; do
  r=transformer_lookaheadcfg_s$s
  for w in 1 1.5 2 3; do
    if [ "$w" = "1" ]; then n=$r; arg=""; else n=${r}_w$w; arg="--cfg_w $w"; fi
    [ -f $W/eval_cfgval/$n/pieces.csv ] || { log "cfgval $n"; $PY scripts/run_eval.py --run $r $arg --cases cases_valid.pkl --out $W/eval_cfgval; }
  done
done
log "LOCAL QUEUE DONE"
