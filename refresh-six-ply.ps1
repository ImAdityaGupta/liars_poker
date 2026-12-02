# Run from PowerShell: .\refresh-six-ply.ps1
# Additional arguments (e.g. --cached) are forwarded to the Python utility.
$ErrorActionPreference = 'Stop'
& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\scripts\refresh_pbs_six_figures.py" @args
exit $LASTEXITCODE
