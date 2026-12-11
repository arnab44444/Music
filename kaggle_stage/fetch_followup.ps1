# Token-free: every 20 minutes, download the outputs of finished follow-up Kaggle kernels (both
# accounts) into the folders the local driver/analysis expect. Exits when all are downloaded.
# Safe to restart (a folder with a .downloaded marker is skipped).
$O = "E:\music\tahc\outputs"
$log = "E:\music\kaggle_stage\fetch_followup.log"
$J = "joytu4"; $A = "arnabbiswas4444"
$map = @(
    @($J, "tahc-repl-seeds",         "$O\replication\seeds"),
    @($A, "tahc-large-static-s1",    "$O\kaggle_large\static_s1"),
    @($A, "tahc-large-section-s2",   "$O\kaggle_large\section_s2"),
    @($A, "tahc-large-lookahead-s2", "$O\kaggle_large\lookahead_s2"),
    @($A, "tahc-large-section-s1",   "$O\kaggle_large\section_s1"),
    @($A, "tahc-large-lookahead-s1", "$O\kaggle_large\lookahead_s1"),
    @($A, "tahc-large-static-s2",    "$O\kaggle_large\static_s2")
)
function Invoke-Kaggle($owner) {
    if ($owner -eq $A) {
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File E:\music\kaggle_stage\kaggle_arnab.ps1 @args 2>&1 | Out-String
    } else {
        & E:\music\.venv\Scripts\kaggle.exe @args 2>&1 | Out-String
    }
}
while ($true) {
    $left = 0
    foreach ($m in $map) {
        $owner, $slug, $dst = $m
        if (Test-Path "$dst\.downloaded") { continue }
        $left++
        $raw = Invoke-Kaggle $owner kernels status "$owner/$slug"
        $st = if ($raw -match 'KernelWorkerStatus\.(\w+)') { $Matches[1] } else { 'NOT_PUSHED' }
        if ($st -in @('COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED')) {
            New-Item -ItemType Directory -Force $dst | Out-Null
            $o = Invoke-Kaggle $owner kernels output "$owner/$slug" -p $dst
            "[$(Get-Date)] $owner/$slug status=$st downloaded: $($o.Trim() -replace '\s+', ' ')" | Out-File -Append -Encoding utf8 $log
            "$st $(Get-Date)" | Out-File -Encoding utf8 "$dst\.downloaded"
            $left--
        }
    }
    if ($left -eq 0) { "[$(Get-Date)] all follow-up kernels downloaded" | Out-File -Append -Encoding utf8 $log; break }
    Start-Sleep -Seconds 1200
}
