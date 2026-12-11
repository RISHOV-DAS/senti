$ErrorActionPreference = 'Stop'

if (-not (Test-Path '.venv')) {
  python -m venv .venv
}
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Push-Location frontend
try {
  npm install
} finally {
  Pop-Location
}
Write-Host 'Setup complete. Start the API and frontend using the commands in README.md.'
