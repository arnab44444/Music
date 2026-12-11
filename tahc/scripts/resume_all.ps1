# Detached driver: safe to re-launch at any time. Finished work is skipped, an interrupted
# training run resumes from its last checkpoint (resume.pt), evaluations are re-run whole.
$ErrorActionPreference = "Continue"
Set-Location E:\music\tahc
# guard: never run two drivers at once (they would write the same run directories)
$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'scripts[\\/](train|run_eval|eval_nll|run_queue|eval_kaggle|replication[\\/]replicate_base)\.py' }
if ($busy) { "[$(Get-Date)] another job is already running (pid $($busy[0].ProcessId)); exiting" | Out-File -Append -Encoding utf8 "E:\music\tahc\outputs\logs\driver.log"; exit 0 }
$py = "E:\music\.venv\Scripts\python.exe"
$log = "E:\music\tahc\outputs\logs\driver.log"
"[$(Get-Date)] driver start" | Out-File -Append -Encoding utf8 $log

# 1) seed-0 re-evaluations under the EOS-masking protocol (re-run whole if incomplete)
foreach ($r in "transformer_static_s0", "transformer_section_s0") {
    if (-not (Test-Path "outputs\eval\$r\pieces.csv")) {
        "[$(Get-Date)] eval $r" | Out-File -Append -Encoding utf8 $log
        & $py scripts\run_eval.py --run $r *> "outputs\logs\${r}_eval_v2.log"
    }
}

# 2) remaining training queue (run_queue skips finished runs and finished evaluations)
$jobs = "transformer:btc:0,lstm:static:0,transformer:static:1,transformer:section:1,transformer:lookahead:1,lstm:static:1,transformer:static:2,transformer:section:2,transformer:lookahead:2,lstm:static:2,transformer:btc:1,transformer:btc:2,transformer:lookahead:0:aux,transformer:lookahead:1:aux,transformer:lookahead:2:aux"
"[$(Get-Date)] queue start" | Out-File -Append -Encoding utf8 $log
& $py scripts\run_queue.py --eval --steps 20000 --jobs $jobs 2>&1 | Out-File -Append -Encoding utf8 $log

# 3) generation evaluation of downloaded Kaggle checkpoints (small / medium scale)
"[$(Get-Date)] kaggle evals start" | Out-File -Append -Encoding utf8 $log
& $py scripts\eval_kaggle.py 2>&1 | Out-File -Append -Encoding utf8 $log

# 4) horizon test (E3): 64-bar plans, real set only, main conditioning variants x 3 seeds
"[$(Get-Date)] horizon evals start" | Out-File -Append -Encoding utf8 $log
foreach ($v in "static", "section", "lookahead", "btc", "lookaheadaux") {
    foreach ($s in 0, 1, 2) {
        $r = "transformer_${v}_s$s"
        if ((Test-Path "outputs\runs\$r\best.pt") -and -not (Test-Path "outputs\eval_h64\$r\pieces.csv")) {
            & $py scripts\run_eval.py --run $r --cases cases_h64.pkl --sets real --out outputs/eval_h64 *> "outputs\logs\h64_${r}_eval.log"
        }
    }
}

# 5) cross-dataset zero-shot (POP909) and segmentation-granularity sensitivity (real plans only)
"[$(Get-Date)] pop909 / segmentation-sensitivity evals start" | Out-File -Append -Encoding utf8 $log
$evalSets = @(@("cases_pop909.pkl", "eval_pop909", @("static", "section", "lookahead", "btc", "lookaheadaux")),
              @("cases_seg_fine.pkl", "eval_seg_fine", @("static", "section", "lookahead")),
              @("cases_seg_coarse.pkl", "eval_seg_coarse", @("static", "section", "lookahead")))
foreach ($es in $evalSets) {
    foreach ($v in $es[2]) {
        foreach ($s in 0, 1, 2) {
            $r = "transformer_${v}_s$s"
            if ((Test-Path "outputs\runs\$r\best.pt") -and -not (Test-Path "outputs\$($es[1])\$r\pieces.csv")) {
                & $py scripts\run_eval.py --run $r --cases $es[0] --sets real --out "outputs/$($es[1])" *> "outputs\logs\$($es[1])_${r}.log"
            }
        }
    }
}

# 6) larger model (~59 M; d=640, 12 layers, 10 heads), one seed per main variant (scale study)
"[$(Get-Date)] large-model runs start" | Out-File -Append -Encoding utf8 $log
foreach ($v in "static", "section", "lookahead") {
    $r = "transformer_${v}_s0"
    if (-not (Test-Path "outputs\runs_large\$r\done.json")) {
        & $py scripts\train.py --variant $v --seed 0 --steps 20000 --d_model 640 --n_layers 12 --n_heads 10 --batch 8 --accum 2 --out outputs/runs_large *> "outputs\logs\large_${r}.log"
    }
    # evaluate only a finished run: a crashed run (e.g. disk full) leaves an early best.pt behind
    if (-not (Test-Path "outputs\runs_large\$r\done.json")) {
        "[$(Get-Date)] $r training did not finish; skipping its evaluation" | Out-File -Append -Encoding utf8 $log
        continue
    }
    if ((Test-Path "outputs\runs_large\$r\best.pt") -and -not (Test-Path "outputs\nll_large\$r.json")) {
        & $py scripts\eval_nll.py --run $r --runs_dir outputs/runs_large --out outputs/nll_large *> "outputs\logs\large_${r}_nll.log"
    }
    if ((Test-Path "outputs\runs_large\$r\best.pt") -and -not (Test-Path "outputs\eval_large\$r\pieces.csv")) {
        & $py scripts\run_eval.py --run $r --runs_dir outputs/runs_large --out outputs/eval_large *> "outputs\logs\large_${r}_eval.log"
    }
}
# 7) follow-up variants (added after the main study; design fixed in docs/research_design.md):
#    gated lookahead, full-plan header, lookahead + control dropout (CFG). Seed 0 of each first.
"[$(Get-Date)] follow-up runs start" | Out-File -Append -Encoding utf8 $log
$fu = "transformer:gated:0,transformer:fullplan:0,transformer:lookahead:0:cfg," +
      "transformer:gated:1,transformer:fullplan:1,transformer:lookahead:1:cfg," +
      "transformer:gated:2,transformer:fullplan:2,transformer:lookahead:2:cfg"
& $py scripts\run_queue.py --jobs $fu --eval *> "outputs\logs\followup_queue.log"
# CFG weight chosen on validation cases with seed 0 only, then applied to all seeds on test
$c0 = "transformer_lookaheadcfg_s0"
if (Test-Path "outputs\runs\$c0\done.json") {
    if (-not (Test-Path "outputs\eval_cfgval\$c0\pieces.csv")) {
        & $py scripts\run_eval.py --run $c0 --cases cases_valid.pkl --out outputs/eval_cfgval *> "outputs\logs\cfgval_w1.log"
    }
    foreach ($w in "1.5", "2", "3") {
        if (-not (Test-Path "outputs\eval_cfgval\${c0}_w$w\pieces.csv")) {
            & $py scripts\run_eval.py --run $c0 --cases cases_valid.pkl --out outputs/eval_cfgval --cfg_w $w *> "outputs\logs\cfgval_w$w.log"
        }
    }
    & $py scripts\cfg_select.py $c0 *> "outputs\logs\cfg_select.log"
    if (Test-Path "outputs\cfg_choice.json") {
        $ws = (Get-Content "outputs\cfg_choice.json" -Raw | ConvertFrom-Json).w_star
        if ($ws -ne 1) {
            foreach ($s in 0..2) {
                $r = "transformer_lookaheadcfg_s$s"
                $wn = "{0:g}" -f [double]$ws
                if ((Test-Path "outputs\runs\$r\done.json") -and -not (Test-Path "outputs\eval\${r}_w$wn\pieces.csv")) {
                    & $py scripts\run_eval.py --run $r --cfg_w $ws *> "outputs\logs\${r}_eval_w$wn.log"
                }
            }
        }
    }
}
# 7b) large (59M) seeds 1-2: any run whose Kaggle kernel ended without a finished checkpoint
#     (quota / cancelled) is trained here instead, same settings as local seed 0 (bf16, batch 8 x 2).
foreach ($v in "static", "section", "lookahead") {
    foreach ($s in 1, 2) {
        $r = "transformer_${v}_s$s"
        $kd = "outputs\kaggle_large\${v}_s$s"
        if ((Test-Path "$kd\outputs\runs\$r\done.json") -or -not (Test-Path "$kd\.downloaded")) { continue }
        if (-not (Test-Path "outputs\runs_large\$r\done.json")) {
            "[$(Get-Date)] large ${r}: Kaggle run did not finish -> training locally" | Out-File -Append -Encoding utf8 $log
            & $py scripts\train.py --variant $v --seed $s --steps 20000 --d_model 640 --n_layers 12 --n_heads 10 --batch 8 --accum 2 --out outputs/runs_large *> "outputs\logs\large_${r}.log"
        }
        if (-not (Test-Path "outputs\runs_large\$r\done.json")) { continue }   # never evaluate a crashed run
        if (-not (Test-Path "outputs\nll_large\$r.json")) {
            & $py scripts\eval_nll.py --run $r --runs_dir outputs/runs_large --out outputs/nll_large *> "outputs\logs\large_${r}_nll.log"
        }
        if (-not (Test-Path "outputs\eval_large\$r\pieces.csv")) {
            & $py scripts\run_eval.py --run $r --runs_dir outputs/runs_large --out outputs/eval_large *> "outputs\logs\large_${r}_eval.log"
        }
    }
}

# 8) base-paper replication, Transformer seed 2 (did not fit in the Kaggle quota; LSTM s1/s2 and
#    Transformer s1 run on Kaggle). Same script and data file as the Kaggle runs.
$rr = "outputs\replication\local\outputs\transformer_s2"
if (-not (Test-Path "$rr\results.json")) {
    "[$(Get-Date)] replication transformer s2" | Out-File -Append -Encoding utf8 $log
    & $py scripts\replication\replicate_base.py --data E:\music\kaggle_stage\tahc-replication-data\base_tokens.pkl --arch transformer --seed 2 --out $rr *> "outputs\logs\repl_transformer_s2.log"
}

# 10) confirmatory re-test of the follow-ups on fresh cases (docs/research_design.md, 2026-12-10)
#     and POP909 zero-shot for the follow-up variants. CFG uses the frozen w* = 2.
"[$(Get-Date)] confirmatory evals start" | Out-File -Append -Encoding utf8 $log
if (-not (Test-Path "outputs\eval_confirm\real_reference\pieces.csv")) {
    & $py scripts\run_eval.py --real_reference --cases cases_confirm.pkl --out outputs/eval_confirm *> "outputs\logs\eval_confirm_real_reference.log"
}
$confirm = @(@("cases_confirm.pkl", "eval_confirm", "real,swap,contrast"), @("cases_pop909.pkl", "eval_pop909", "real"))
foreach ($cs in $confirm) {
    $vars = if ($cs[1] -eq "eval_confirm") { @("lookahead", "gated", "fullplan", "lookaheadcfg", "section") } else { @("gated", "fullplan", "lookaheadcfg") }
    foreach ($v in $vars) {
        foreach ($s in 0, 1, 2) {
            $r = "transformer_${v}_s$s"
            $extra = @(); $name = $r
            if ($v -eq "lookaheadcfg") { $extra = @("--cfg_w", "2"); $name = "${r}_w2" }
            if ((Test-Path "outputs\runs\$r\done.json") -and -not (Test-Path "outputs\$($cs[1])\$name\pieces.csv")) {
                & $py scripts\run_eval.py --run $r --cases $cs[0] --sets $cs[2] --out "outputs/$($cs[1])" @extra *> "outputs\logs\$($cs[1])_${name}.log"
            }
        }
    }
}

# 9) summary tables (re-run at every driver end; cheap)
& $py scripts\analyze.py *> "outputs\logs\analyze_auto.log"
& $py scripts\replication\summarize_repl.py *> "outputs\tables\replication_summary.txt"
"[$(Get-Date)] driver end" | Out-File -Append -Encoding utf8 $log
