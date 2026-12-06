# Push pending Kaggle kernels in order as GPU slots free up (max 2 concurrent sessions).
# Safe to restart: a kernel already pushed successfully (recorded in the log) is never pushed
# again, because re-pushing would restart a running kernel.
param([string[]]$Slugs = @("tahc-medium-aux", "tahc-medium-s2", "tahc-small-aux", "tahc-repl-lstm", "tahc-repl-tf"))
$k = "E:\music\.venv\Scripts\kaggle.exe"
$log = "E:\music\kaggle_stage\push_pending.log"
Set-Location E:\music\kaggle_stage
foreach ($slug in $Slugs) {
    if ((Test-Path $log) -and (Select-String -Path $log -Pattern "\] $slug : Kernel version \d+ successfully pushed" -Quiet)) { continue }
    for ($i = 0; $i -lt 400; $i++) {   # up to ~20 h
        $o = & $k kernels push -p "kernel_$slug" 2>&1 | Out-String
        "[$(Get-Date)] $slug : $($o.Trim())" | Out-File -Append -Encoding utf8 $log
        if ($o -match "successfully pushed") { break }
        Start-Sleep -Seconds 180
    }
}
"[$(Get-Date)] done" | Out-File -Append -Encoding utf8 $log
