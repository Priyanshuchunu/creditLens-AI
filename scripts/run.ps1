$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $env:OMP_NUM_THREADS='2'
    $env:OPENBLAS_NUM_THREADS='2'
    & ./.venv/Scripts/python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
    exit $LASTEXITCODE
} finally { Pop-Location }
