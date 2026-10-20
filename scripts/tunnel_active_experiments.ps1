param(
    [int]$Local30ClaimPort = 18779,
    [int]$LocalAdaptivePort = 18776
)

$ErrorActionPreference = 'Stop'
$tunnels = @(
    @{ Name = '30-claim'; Port = $Local30ClaimPort; Script = Join-Path $PSScriptRoot 'tunnel_cfr_plus_30_full_recursive.ps1' },
    @{ Name = '18-claim adaptive'; Port = $LocalAdaptivePort; Script = Join-Path $PSScriptRoot 'tunnel_cfr_plus_18_adaptive_lr.ps1' }
)
$children = @{}

Write-Host "30-claim dashboard: http://127.0.0.1:$Local30ClaimPort/"
Write-Host "18-claim adaptive dashboard: http://127.0.0.1:$LocalAdaptivePort/"
Write-Host 'Keep this window open; Ctrl+C stops only tunnels started here.'

try {
    while ($true) {
        foreach ($tunnel in $tunnels) {
            $name = $tunnel.Name
            $child = $children[$name]
            if ($null -ne $child -and -not $child.HasExited) {
                continue
            }
            if (Get-NetTCPConnection -LocalPort $tunnel.Port -State Listen -ErrorAction SilentlyContinue) {
                if ($null -eq $child) {
                    Write-Host "$name port $($tunnel.Port) is already open; using the existing tunnel."
                }
                continue
            }
            $arguments = @(
                '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                ('"{0}"' -f $tunnel.Script),
                '-LocalPort', [string]$tunnel.Port
            )
            $children[$name] = Start-Process -FilePath 'powershell.exe' `
                -ArgumentList $arguments -WindowStyle Hidden -PassThru
            Write-Host "Started $name tunnel (PID $($children[$name].Id))."
        }
        Start-Sleep -Seconds 5
    }
}
finally {
    foreach ($child in $children.Values) {
        if ($null -ne $child -and -not $child.HasExited) {
            Stop-Process -Id $child.Id -ErrorAction SilentlyContinue
        }
    }
}
