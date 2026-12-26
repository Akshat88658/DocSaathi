# Development launcher: starts FastAPI backend (127.0.0.1:8000) and Vite dev server (127.0.0.1:5173) together.
# Stop both with Ctrl+C (or close their windows).

param(
    [string]$BaseDir = "D:\OfflineRAG",
    [string]$OllamaModelsDir = "D:\ollama_models",
    [int]$ApiPort = 8000
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$VenvPython = Join-Path $BaseDir ".venv\Scripts\python.exe"
$FrontendDir = Join-Path $RepoRoot "frontend"

if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found at $VenvPython. Run .\scripts\setup.ps1 first."
}

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
$env:ANONYMIZED_TELEMETRY = "False"
$env:DO_NOT_TRACK = "1"
$env:OLLAMA_MODELS = $OllamaModelsDir
$env:RAG_MODELS_DIR = Join-Path $BaseDir "models"
$env:HF_HOME = Join-Path $BaseDir "hf_cache"
$env:PATH = "C:\Program Files\Tesseract-OCR;C:\Program Files\LibreOffice\program;$env:LOCALAPPDATA\Programs\Ollama;$env:PATH"

# Ensure local Ollama is running
$ollamaUp = $false
try {
    $tcp = New-Object System.Net.Sockets.TcpClient("127.0.0.1", 11434)
    $tcp.Close()
    $ollamaUp = $true
} catch {
    $ollamaUp = $false
}
if (-not $ollamaUp -and (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "[ollama] Starting local Ollama server..." -ForegroundColor Yellow
    Start-Process -FilePath (Get-Command ollama).Source -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 2
}

Write-Host "[backend] Starting FastAPI dev server on http://127.0.0.1:$ApiPort ..." -ForegroundColor Cyan
$backendProc = Start-Process -FilePath $VenvPython `
    -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "$ApiPort", "--reload" `
    -WorkingDirectory $RepoRoot `
    -PassThru

try {
    Write-Host "[frontend] Starting Vite dev server on http://127.0.0.1:5173 ..." -ForegroundColor Green
    Push-Location $FrontendDir
    try {
        npm run dev
    } finally {
        Pop-Location
    }
} finally {
    if ($backendProc -and -not $backendProc.HasExited) {
        Write-Host "[backend] Stopping FastAPI dev server..." -ForegroundColor Yellow
        Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    }
}
