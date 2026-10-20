param(
    [string]$SshHost = 'ssh3.vast.ai',
    [int]$SshPort = 30660
)

$key = Join-Path $HOME '.ssh/arena_key'
if (-not (Test-Path -LiteralPath $key)) {
    throw "SSH key not found: $key"
}

Write-Host 'Open http://127.0.0.1:18780/ while this tunnel is running.'
ssh -i $key -o BatchMode=yes -o ExitOnForwardFailure=yes -p $SshPort `
    -L '18780:127.0.0.1:18780' -N "root@$SshHost"
