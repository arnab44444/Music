#!/usr/bin/env bash
# R6 / R7: fetch finished Kaggle kernels, place runs + NLL, evaluate locally one at a time. Resumable.
#   R6 soumyamallikarka/tahc-seed3, tahc-seed4 -> runs/, nll/, eval/
#   R7 djfox007/tahc-hw-a, tahc-hw-b            -> runs_t4/, nll_t4/, eval_t4/
set -u
PY=E:/music/.venv/Scripts/python.exe
T=E:/music/tahc
W=C:/tahc_work
export PYTHONPATH=$T/src
cd $T
log() { echo "[$(date '+%F %T')] $*"; }
ps() { powershell -NoProfile -ExecutionPolicy Bypass -File "E:\\music\\kaggle_stage\\$1" "${@:2}"; }

declare -A ACC=([tahc-seed3]="kaggle_soumya.ps1 soumyamallikarka" [tahc-seed4]="kaggle_soumya.ps1 soumyamallikarka"
                [tahc-hw-a]="kaggle_djfox.ps1 djfox007" [tahc-hw-b]="kaggle_djfox.ps1 djfox007")
declare -A RUNS=([tahc-seed3]="section_s3 lookahead_s3" [tahc-seed4]="section_s4 lookahead_s4"
                 [tahc-hw-a]="section_s0 lookahead_s0" [tahc-hw-b]="gated_s0")

while :; do
  left=0
  for slug in tahc-seed3 tahc-seed4 tahc-hw-a tahc-hw-b; do
    case $slug in tahc-hw-*) R=runs_t4; N=nll_t4; E=eval_t4;; *) R=runs; N=nll; E=eval;; esac
    set -- ${ACC[$slug]}; script=$1; user=$2
    o=$W/kaggle_out/$slug
    if [ ! -f $o/.fetched ]; then
      st=$(ps $script kernels status $user/$slug 2>&1)
      case "$st" in
        *COMPLETE*) log "fetch $slug"; mkdir -p $o; ps $script kernels output $user/$slug -p "C:\\tahc_work\\kaggle_out\\$slug" > /dev/null 2>&1 && touch $o/.fetched;;
        *ERROR*|*CANCEL*) log "KERNEL FAILED $slug: $st"; touch $o/.failed; continue;;
        *) left=1; continue;;
      esac
    fi
    [ -f $o/.fetched ] || { left=1; continue; }
    for r in ${RUNS[$slug]}; do
      run=transformer_$r
      if [ ! -f $o/outputs/runs/$run/done.json ]; then log "MISSING TRAINED RUN $slug/$run"; continue; fi
      mkdir -p $W/$R $W/$N
      [ -f $W/$R/$run/best.pt ] || cp -r $o/outputs/runs/$run $W/$R/
      if [ -f $o/outputs/nll/$run.json ]; then cp -n $o/outputs/nll/$run.json $o/outputs/nll/${run}_pieces.csv $W/$N/ 2>/dev/null
      else [ -f $W/$N/$run.json ] || { log "nll $R/$run (local)"; $PY scripts/eval_nll.py --run $run --runs_dir $W/$R --data $W/dataset --out $W/$N; }; fi
      [ -f $W/$E/$run/pieces.csv ] || { log "eval $R/$run"; $PY scripts/run_eval.py --run $run --runs_dir $W/$R --out $W/$E || log "EVAL FAILED $run"; }
    done
  done
  [ $left = 0 ] && break
  sleep 600
done
log "KAGGLE EVAL QUEUE DONE"
