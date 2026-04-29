$venvPython = ".\.venv\Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "Creating virtual environment..."
    python -m venv .venv
}

Write-Host "Installing dependencies..."
& $venvPython -m pip install -r requirements.txt

Write-Host "Starting capture pipeline..."
& $venvPython .\src\capture_pipeline.py --config .\config\camera.example.json
