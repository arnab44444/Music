# Detached driver: safe to re-launch at any time. Finished work is skipped, an interrupted
# training run resumes from its last checkpoint (resume.pt), evaluations are re-run whole.
$ErrorActionPreference = "Continue"
Set-Location E:\music\tahc
# guard: never run two drivers at once (they would write the same run directories)
$busy = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'scripts[\\/](train|run_eval|eval_nll|run_queue)\.py' }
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
    if ((Test-Path "outputs\runs_large\$r\best.pt") -and -not (Test-Path "outputs\nll_large\$r.json")) {
        & $py scripts\eval_nll.py --run $r --runs_dir outputs/runs_large --out outputs/nll_large *> "outputs\logs\large_${r}_nll.log"
    }
    if ((Test-Path "outputs\runs_large\$r\best.pt") -and -not (Test-Path "outputs\eval_large\$r\pieces.csv")) {
        & $py scripts\run_eval.py --run $r --runs_dir outputs/runs_large --out outputs/eval_large *> "outputs\logs\large_${r}_eval.log"
    }
}
"[$(Get-Date)] driver end" | Out-File -Append -Encoding utf8 $log
