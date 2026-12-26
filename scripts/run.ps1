# Offline launcher for Offline Multimodal RAG (Project ID: PCSE28-005)
# Enforces HF_HUB_OFFLINE=1, disables telemetry, uses D: venv/models, and starts Streamlit.

param(
    [string]$BaseDir = "D:\OfflineRAG",
    [string]$OllamaModelsDir = "D:\ollama_models",
    [int]$Port = 8501
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$VenvPython = Join-Path $BaseDir ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found at $VenvPython. Run .\scripts\setup.ps1 first."
}

# Enforce offline mode & disable telemetry
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:ANONYMIZED_TELEMETRY = "False"
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"
$env:DO_NOT_TRACK = "1"

# Point to D: models and Ollama storage
$env:OLLAMA_MODELS = $OllamaModelsDir
$env:RAG_MODELS_DIR = Join-Path $BaseDir "models"
$env:HF_HOME = Join-Path $BaseDir "hf_cache"
$env:PATH = "C:\Program Files\Tesseract-OCR;C:\Program Files\LibreOffice\program;$env:LOCALAPPDATA\Programs\Ollama;$env:PATH"

# Start local Ollama in the background if port 11434 is not already listening
$ollamaListening = $false
try {
    $tcp = New-Object System.Net.Sockets.TcpClient("127.0.0.1", 11434)
    $tcp.Close()
    $ollamaListening = $true
} catch {
    $ollamaListening = $false
}

if (-not $ollamaListening) {
    $OllamaExe = (Get-Command ollama -ErrorAction SilentlyContinue).Source
    if ($OllamaExe) {
        Write-Host "[ollama] Starting local Ollama server..." -ForegroundColor Yellow
        Start-Process -FilePath $OllamaExe -ArgumentList "serve" -WindowStyle Hidden
        Start-Sleep -Seconds 3
    } else {
        Write-Host "[warn] Ollama executable not found; UI will show setup instructions." -ForegroundColor Yellow
    }
}

Push-Location $RepoRoot
try {
    Write-Host "[check] Verifying local models and Ollama (offline)..." -ForegroundColor Cyan
    & $VenvPython scripts/download_models.py --check-only
    Write-Host "[ui] Starting Streamlit on http://127.0.0.1:$Port ..." -ForegroundColor Green
    & $VenvPython -m streamlit run app.py --server.address 127.0.0.1 --server.port $Port --browser.gatherUsageStats false
} finally {
    Pop-Location
}
