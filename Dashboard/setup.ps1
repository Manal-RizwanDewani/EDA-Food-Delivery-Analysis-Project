$ErrorActionPreference = 'Stop'

$DashboardVenvPath = Join-Path $PSScriptRoot '.venv'
$DashboardPythonPath = Join-Path $DashboardVenvPath 'Scripts\python.exe'
$RequirementsPath = Join-Path $PSScriptRoot '..\requirement.txt'

if (-not (Test-Path -LiteralPath $DashboardPythonPath)) {
    python -m venv $DashboardVenvPath
}

& $DashboardPythonPath -m pip install -r $RequirementsPath
Write-Host 'Dashboard environment is ready. Launch with: powershell -ExecutionPolicy Bypass -File .\run_dashboard.ps1'
