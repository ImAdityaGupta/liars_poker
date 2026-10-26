# Open http://127.0.0.1:18794/. Reconnect after network interruptions.
# Closing this supervisor stops future reconnect attempts. It changes no VM jobs.
$tunnelMutex = [System.Threading.Mutex]::new($false, 'Local\LiarsPokerRDashboard18794')
$tunnelOwnsMutex = $false
try {
    try { $tunnelOwnsMutex = $tunnelMutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $tunnelOwnsMutex = $true }
    if (-not $tunnelOwnsMutex) { exit 0 }
    $tunnelLog = Join-Path (Split-Path $PSScriptRoot -Parent) 'artifacts\cfr69_r_dashboard_tunnel.log'
    while ($true) {
        Add-Content -LiteralPath $tunnelLog -Value "$(Get-Date -Format o) Connecting port 18794"
        & ssh -i "$HOME/.ssh/arena_key" -o BatchMode=yes -o ExitOnForwardFailure=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -N -L 127.0.0.1:18794:127.0.0.1:18794 -p 19239 root@175.155.64.241 2>> $tunnelLog
        Add-Content -LiteralPath $tunnelLog -Value "$(Get-Date -Format o) SSH exited ($LASTEXITCODE); reconnecting in 5 seconds"
        Start-Sleep -Seconds 5
    }
} finally {
    if ($tunnelOwnsMutex) { $tunnelMutex.ReleaseMutex() }
    $tunnelMutex.Dispose()
}
