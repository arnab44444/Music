# Token-free local watchdog for the TAHC experiment queue.
# Run once in a normal PowerShell window (outside VS Code) and leave the window open:
#     powershell -ExecutionPolicy Bypass -File E:\music\tahc\scripts\local_watchdog.ps1
# Every 10 minutes it checks whether the driver (resume_all.ps1 / any training or evaluation job)
# is running; if nothing is running and work remains, it starts the driver again. The driver is
# safe to restart: finished work is skipped and training resumes exactly from resume.pt.
# It also warns when drive E: has less than 3 GB free. Stop it any time with Ctrl+C.

$driver = "E:\music\tahc\scripts\resume_all.ps1"
$probe  = "E:\music\tahc\scripts\watchdog_check.ps1"
$log    = "E:\music\tahc\outputs\logs\local_watchdog.log"

function Write-Log($msg) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $msg"
    Write-Host $line
    $line | Out-File -Append -Encoding utf8 $log
}

Write-Log "local watchdog started (checks every 10 minutes; Ctrl+C to stop)"
while ($true) {
    $out = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $probe 2>$null
    $get = { param($k) (($out | Where-Object { $_ -like "$k=*" }) -replace "^$k=", "" -split '\s')[0] }
    $alive = (& $get "DRIVER_ALIVE") -eq "True"
    $remaining = 0
    foreach ($k in "LOCAL_REMAINING", "KAGGLE_EVAL_REMAINING", "H64_REMAINING", "EXTRA_REMAINING") {
        $v = & $get $k
        if ($v -match '^\d+$') { $remaining += [int]$v }
    }
    $free = & $get "DISK_E_FREE_GB"
    $training = ($out | Where-Object { $_ -like "TRAINING=*" -or $_ -like "EVAL_RUNNING=*" }) -join " "

    if ($free -and [double]$free -lt 3) {
        Write-Log "WARNING: only $free GB free on E: - checkpoints may fail. Free some space."
    }
    if ($alive) {
        Write-Log "ok: driver running, $remaining work items left. $training"
    } elseif ($remaining -gt 0) {
        Write-Log "driver NOT running and $remaining work items left -> restarting driver"
        Start-Process powershell.exe -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File", $driver
    } else {
        Write-Log "all experiment work is finished. Watchdog stopping."
        break
    }
    Start-Sleep -Seconds 600
}
