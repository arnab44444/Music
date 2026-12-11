# Read-only status probe used by the watchdog. Prints KEY=VALUE lines; changes nothing.
$O = "E:\music\tahc\outputs"
$procs = Get-CimInstance Win32_Process
$py = $procs | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'scripts[\\/](train|run_eval|eval_nll|run_queue|eval_kaggle|replication[\\/]replicate_base)\.py' }
"DRIVER_ALIVE=$([bool]$py)"
$free = [math]::Round((Get-PSDrive E).Free / 1GB, 2)
"DISK_E_FREE_GB=$free" + $(if ($free -lt 3) { "  <-- LOW: free space before checkpoints fail" } else { "" })
"RETRIER_ALIVE=$([bool]($procs | Where-Object { $_.CommandLine -match 'push_pending\.ps1' }))"
$pl0 = "E:\music\kaggle_stage\push_pending.log"
$unpushed = @("tahc-medium-aux", "tahc-medium-s2", "tahc-small-aux", "tahc-repl-lstm", "tahc-repl-tf") | Where-Object { -not ((Test-Path $pl0) -and (Select-String -Path $pl0 -Pattern "\] $_ : Kernel version \d+ successfully pushed" -Quiet)) }
"KAGGLE_UNPUSHED=$($unpushed -join ',')"
$runs = foreach ($v in 'static','section','lookahead','btc') { foreach ($s in 0..2) { "transformer_${v}_s$s" } }
$runs += foreach ($s in 0..2) { "lstm_static_s$s" }
$runs += foreach ($s in 0..2) { "transformer_lookaheadaux_s$s" }
$h64 = foreach ($v in 'static','section','lookahead','btc','lookaheadaux') { foreach ($s in 0..2) { "transformer_${v}_s$s" } }
"H64_REMAINING=$(@($h64 | Where-Object { -not (Test-Path "$O\eval_h64\$_\pieces.csv") }).Count)"
$main3 = foreach ($v in 'static','section','lookahead') { foreach ($s in 0..2) { "transformer_${v}_s$s" } }
$extra = @($h64 | Where-Object { -not (Test-Path "$O\eval_pop909\$_\pieces.csv") }).Count +
         @($main3 | Where-Object { -not (Test-Path "$O\eval_seg_fine\$_\pieces.csv") }).Count +
         @($main3 | Where-Object { -not (Test-Path "$O\eval_seg_coarse\$_\pieces.csv") }).Count +
         @('static','section','lookahead' | Where-Object { -not (Test-Path "$O\eval_large\transformer_${_}_s0\pieces.csv") }).Count
# follow-up variants: 9 runs evaluated + CFG weight chosen (+ CFG test evals if w* != 1)
$fu = foreach ($v in 'gated','fullplan','lookaheadcfg') { foreach ($s in 0..2) { "transformer_${v}_s$s" } }
$extra += @($fu | Where-Object { -not (Test-Path "$O\eval\$_\pieces.csv") }).Count
if (-not (Test-Path "$O\cfg_choice.json")) { $extra += 1 } else {
    $ws = (Get-Content "$O\cfg_choice.json" -Raw | ConvertFrom-Json).w_star
    if ($ws -ne 1) { $wn = "{0:g}" -f [double]$ws; $extra += @(0..2 | Where-Object { -not (Test-Path "$O\eval\transformer_lookaheadcfg_s${_}_w$wn\pieces.csv") }).Count }
}
if (-not (Test-Path "$O\replication\local\outputs\transformer_s2\results.json")) { $extra += 1 }
# confirmatory set (step 10): 5 variants x 3 seeds + real reference; POP909 for the follow-ups
$cf = foreach ($v in 'lookahead','gated','fullplan','lookaheadcfg','section') { foreach ($s in 0..2) { if ($v -eq 'lookaheadcfg') { "transformer_${v}_s${s}_w2" } else { "transformer_${v}_s$s" } } }
$extra += @($cf + 'real_reference' | Where-Object { -not (Test-Path "$O\eval_confirm\$_\pieces.csv") }).Count
$pp = foreach ($v in 'gated','fullplan','lookaheadcfg') { foreach ($s in 0..2) { if ($v -eq 'lookaheadcfg') { "transformer_${v}_s${s}_w2" } else { "transformer_${v}_s$s" } } }
$extra += @($pp | Where-Object { -not (Test-Path "$O\eval_pop909\$_\pieces.csv") }).Count
# large seeds 1-2 (Kaggle, or local fallback in driver step 7b) must all end up evaluated
$large12 = foreach ($v in 'static','section','lookahead') { foreach ($s in 1, 2) { "transformer_${v}_s$s" } }
$extra += @($large12 | Where-Object { -not (Test-Path "$O\eval_large\$_\pieces.csv") }).Count
"EXTRA_REMAINING=$extra   (pop909 + segmentation-sensitivity + large-model + follow-up + replication)"
$missing = $runs | Where-Object { -not (Test-Path "$O\eval\$_\pieces.csv") }
$kmissing = Get-ChildItem "$O\kaggle_*\*\outputs\runs\*" -Directory -ErrorAction SilentlyContinue | Where-Object { Test-Path "$($_.FullName)\done.json" } | Where-Object {
    $scale = ($_.FullName -replace '.*\\kaggle_([^\\]+)\\.*', '$1'); -not (Test-Path "$O\eval_$scale\$($_.Name)\pieces.csv") }
"LOCAL_REMAINING=$(@($missing).Count)"
"KAGGLE_EVAL_REMAINING=$(@($kmissing).Count)"
$cur = Get-ChildItem "$O\runs" -Directory | Where-Object { -not (Test-Path "$($_.FullName)\done.json") } | Select-Object -First 1
if ($cur) { $l = Get-Content "$($cur.FullName)\log.jsonl" -Tail 1 -ErrorAction SilentlyContinue; "TRAINING=$($cur.Name) $(($l | ConvertFrom-Json).step)/20000 last_write=$((Get-Item "$($cur.FullName)\log.jsonl").LastWriteTime.ToString('HH:mm'))" }
$evp = $py | Where-Object { $_.CommandLine -match 'run_eval|eval_nll|eval_kaggle' } | Select-Object -First 1
if ($evp) { "EVAL_RUNNING=" + ($evp.CommandLine -replace '.*scripts', 'scripts') }
"TRACEBACK_LOGS=" + ((Select-String -Path "$O\logs\*.log" -Pattern 'Traceback' -List -ErrorAction SilentlyContinue).Filename -join ',')
$pl = "E:\music\kaggle_stage\push_pending.log"
"MEDIUM_S1_PUSHED=$((Test-Path $pl) -and (Select-String -Path $pl -Pattern 'tahc-medium-s1 : Kernel version \d+ successfully pushed' -Quiet))"
"PUSH_LOG_LAST=" + (Get-Content $pl -Tail 1 -ErrorAction SilentlyContinue)
foreach ($k in @(@('tahc-small-ablation', "$O\kaggle_small\ablation"), @('tahc-medium-s0', "$O\kaggle_medium\s0"), @('tahc-medium-s1', "$O\kaggle_medium\s1"), @('tahc-medium-aux', "$O\kaggle_medium\auxloss"), @('tahc-medium-s2', "$O\kaggle_medium\s2"), @('tahc-small-aux', "$O\kaggle_small\auxloss"), @('tahc-repl-lstm', "$O\replication\lstm"), @('tahc-repl-tf', "$O\replication\transformer"))) {
    $raw = (& E:\music\.venv\Scripts\kaggle.exe kernels status "joytu4/$($k[0])" 2>&1 | Out-String)
    $st = if ($raw -match 'KernelWorkerStatus\.(\w+)') { $Matches[1] } else { 'NOT_CREATED' }
    $dl = [bool](Get-ChildItem $k[1] -Filter *.log -ErrorAction SilentlyContinue)
    "KAGGLE $($k[0])=$($st.Trim()) downloaded=$dl"
}

