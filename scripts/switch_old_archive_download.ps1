# Wait until the remote selected-file archive has been packed. Only then stop
# the old local agent-forwarding manager and use the tuned, corrected downloader.
# No remote process, source file, or rental is stopped here.
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$archiveState = Join-Path $repo 'artifacts/six_retirement_plan_20261201/storage_20261202'
$ready = Join-Path $archiveState 'old_policy_check_launched.json'
$deadline = (Get-Date).AddHours(4)
while (-not (Test-Path -LiteralPath $ready)) {
    if ((Get-Date) -gt $deadline) { throw 'Archive was not ready; original manager left untouched' }
    Start-Sleep -Seconds 10
}
$managers = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -match '^python' -and $_.CommandLine -match 'scripts\.manage_old_research_transfer forwarded'
})
$managers | Select-Object ProcessId, CommandLine | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $archiveState 'download_manager_switch.json')
foreach ($manager in $managers) {
    Stop-Process -Id $manager.ProcessId -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 2
& (Join-Path $repo '.venv/Scripts/python.exe') -X utf8 -u -m scripts.manage_old_research_transfer watch *> (Join-Path $archiveState 'tuned_laptop_download.log')
if ($LASTEXITCODE -ne 0) { throw "Archive download exited $LASTEXITCODE; partial file retained" }
