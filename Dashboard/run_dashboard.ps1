$ErrorActionPreference = 'Stop'

$DashboardPythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$DashboardAppPath = Join-Path $PSScriptRoot 'app.py'

if (-not (Test-Path -LiteralPath $DashboardPythonPath)) {
    throw 'Dashboard/.venv is missing. Run: powershell -ExecutionPolicy Bypass -File .\setup.ps1'
}

& $DashboardPythonPath -m streamlit run $DashboardAppPath --server.port 8502
