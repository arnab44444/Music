# ONE script that keeps the whole TAHC experiment plan running without Claude (no tokens).
# Run it once in a normal PowerShell window (outside VS Code) and leave the window open:
#     powershell -ExecutionPolicy Bypass -File E:\music\tahc\scripts\auto_all.ps1
# It replaces local_watchdog.ps1 (close that window first). Every 10 minutes it:
#   1. local GPU: if no training/evaluation job is running and work remains, restarts the driver
#      (resume_all.ps1; finished work is skipped, training resumes exactly from resume.pt);
#   2. Kaggle: pushes the next waiting kernel of each account when a GPU slot is free
#      (a kernel already pushed is never pushed again: re-pushing would restart it);
#   3. Kaggle: downloads the outputs of finished kernels (the driver then evaluates them locally);
#   4. stops when all local work is done and all Kaggle kernels are downloaded and evaluated.
# Log: E:\music\tahc\outputs\logs\auto_all.log. Stop any time with Ctrl+C; safe to restart.

$driver = "E:\music\tahc\scripts\resume_all.ps1"
$probe  = "E:\music\tahc\scripts\watchdog_check.ps1"
$log    = "E:\music\tahc\outputs\logs\auto_all.log"
$plog   = "E:\music\kaggle_stage\push_pending.log"
$KX     = "E:\music\.venv\Scripts\kaggle.exe"
$O      = "E:\music\tahc\outputs"
$J = "joytu4"; $A = "arnabbiswas4444"
# Kaggle kernels in priority order per account: owner, slug, local kernel folder, download folder
$kernels = @(
    @($J, "tahc-repl-seeds",         "kernel_tahc-repl-seeds",               "$O\replication\seeds"),
    @($A, "tahc-large-static-s1",    "kernel_arnab_tahc-large-static-s1",    "$O\kaggle_large\static_s1"),
    @($A, "tahc-large-section-s2",   "kernel_arnab_tahc-large-section-s2",   "$O\kaggle_large\section_s2"),
    @($A, "tahc-large-lookahead-s2", "kernel_arnab_tahc-large-lookahead-s2", "$O\kaggle_large\lookahead_s2"),
    @($A, "tahc-large-section-s1",   "kernel_arnab_tahc-large-section-s1",   "$O\kaggle_large\section_s1"),
    @($A, "tahc-large-lookahead-s1", "kernel_arnab_tahc-large-lookahead-s1", "$O\kaggle_large\lookahead_s1"),
    @($A, "tahc-large-static-s2",    "kernel_arnab_tahc-large-static-s2",    "$O\kaggle_large\static_s2")
)

function Write-Log($msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
    Write-Host $line
    $line | Out-File -Append -Encoding utf8 $log
}

function Invoke-Kaggle($owner) {
    # the second account runs in its own process with its own credentials folder
    if ($owner -eq $A) {
        return (& powershell.exe -NoProfile -ExecutionPolicy Bypass -File E:\music\kaggle_stage\kaggle_arnab.ps1 @args 2>&1 | Out-String)
    }
    return (& $KX @args 2>&1 | Out-String)
}

function Test-Pushed($owner, $folder, $slug) {
    # joytu4 log lines may be "] kernel_x : ..." or "] x : ..."; second-account lines are always
    # "] kernel_arnab_x : ..." (matching the bare slug there would hit joytu4 kernels of the same name)
    if (-not (Test-Path $plog)) { return $false }
    $pat = if ($owner -eq $A) { [regex]::Escape($folder) } else { "(" + [regex]::Escape($folder) + "|" + [regex]::Escape($slug) + ")" }
    return [bool](Select-String -Path $plog -Pattern "\] $pat : Kernel version \d+ successfully pushed" -Quiet)
}

Write-Log "auto_all started (checks every 10 minutes; Ctrl+C to stop)"
while ($true) {
    # ---- 1) local GPU ------------------------------------------------------------------
    $out = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $probe 2>$null
    $get = { param($k) (($out | Where-Object { $_ -like "$k=*" }) -replace "^$k=", "" -split '\s')[0] }
    $alive = (& $get "DRIVER_ALIVE") -eq "True"
    $driverProc = [bool](Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.CommandLine -match 'resume_all\.ps1' })
    $remaining = 0
    foreach ($k in "LOCAL_REMAINING", "KAGGLE_EVAL_REMAINING", "H64_REMAINING", "EXTRA_REMAINING") {
        $v = & $get $k
        if ($v -match '^\d+$') { $remaining += [int]$v }
    }
    $free = & $get "DISK_E_FREE_GB"
    if ($free -and [double]$free -lt 3) { Write-Log "WARNING: only $free GB free on E: - free some space or checkpoints will fail" }
    if ($alive -or $driverProc) {
        Write-Log "local: running, $remaining work items left"
    } elseif ($remaining -gt 0) {
        Write-Log "local: nothing running and $remaining work items left -> starting driver"
        Start-Process powershell.exe -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File", $driver
    } else {
        Write-Log "local: all local work finished"
    }

    # ---- 2) + 3) Kaggle ----------------------------------------------------------------
    $kaggleLeft = 0
    $blocked = @{}   # account -> true once a push failed this round (no free GPU slot / quota)
    foreach ($kk in $kernels) {
        $owner, $slug, $folder, $dst = $kk
        if (Test-Path "$dst\.downloaded") { continue }
        $kaggleLeft++
        if (-not (Test-Pushed $owner $folder $slug)) {
            if ($blocked[$owner]) { continue }   # keep the priority order within an account
            Push-Location E:\music\kaggle_stage
            $o = Invoke-Kaggle $owner kernels push -p $folder
            Pop-Location
            "[$(Get-Date)] $folder : $($o.Trim())" | Out-File -Append -Encoding utf8 $plog
            if ($o -match "successfully pushed") { Write-Log "kaggle: pushed $owner/$slug" }
            else { $blocked[$owner] = $true; Write-Log "kaggle: $owner/$slug waiting ($((($o.Trim()) -split "`n")[0]))" }
            continue
        }
        $raw = Invoke-Kaggle $owner kernels status "$owner/$slug"
        $st = if ($raw -match 'KernelWorkerStatus\.(\w+)') { $Matches[1] } else { 'UNKNOWN' }
        if ($st -in @('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED')) {
            New-Item -ItemType Directory -Force $dst | Out-Null
            $o = Invoke-Kaggle $owner kernels output "$owner/$slug" -p $dst
            "$st $(Get-Date)" | Out-File -Encoding utf8 "$dst\.downloaded"
            Write-Log "kaggle: $owner/$slug finished ($st), outputs downloaded to $dst"
            if ($st -ne 'COMPLETE') { Write-Log "WARNING: $owner/$slug ended with $st - check its log in $dst" }
            $kaggleLeft--
        } else {
            Write-Log "kaggle: $owner/$slug $st"
        }
    }

    # ---- 4) finished? ------------------------------------------------------------------
    if ($remaining -eq 0 -and $kaggleLeft -eq 0 -and -not $alive -and -not $driverProc) {
        Write-Log "ALL EXPERIMENT WORK IS FINISHED (local + Kaggle). auto_all stopping."
        break
    }
    Start-Sleep -Seconds 600
}
