# Repeatable setup script for Offline Multimodal RAG (Project ID: PCSE28-005)
# Keeps venv, models, and caches on D: to preserve C: free space.
# Safe to re-run: skips already-installed tools, venv, and downloaded models.

param(
    [string]$BaseDir = "D:\OfflineRAG",
    [string]$OllamaModelsDir = "D:\ollama_models",
    [string]$OllamaModel = "qwen2.5:1.5b"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$VenvDir = Join-Path $BaseDir ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

Write-Host "=== Offline Multimodal RAG Setup ===" -ForegroundColor Cyan

# 1. Create D: directories & persistent user environment variables
$dirs = @(
    $OllamaModelsDir,
    (Join-Path $BaseDir "models\embeddings"),
    (Join-Path $BaseDir "models\whisper"),
    (Join-Path $BaseDir "pip_cache"),
    (Join-Path $BaseDir "hf_cache"),
    (Join-Path $BaseDir "data")
)
foreach ($d in $dirs) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}
setx OLLAMA_MODELS $OllamaModelsDir | Out-Null
setx PIP_CACHE_DIR (Join-Path $BaseDir "pip_cache") | Out-Null
setx HF_HOME (Join-Path $BaseDir "hf_cache") | Out-Null
setx RAG_MODELS_DIR (Join-Path $BaseDir "models") | Out-Null
$env:OLLAMA_MODELS = $OllamaModelsDir
$env:PIP_CACHE_DIR = Join-Path $BaseDir "pip_cache"
$env:HF_HOME = Join-Path $BaseDir "hf_cache"
$env:RAG_MODELS_DIR = Join-Path $BaseDir "models"

# 2. Check / install missing tools with winget
function Ensure-WingetTool {
    param([string]$CheckPath, [string]$CommandName, [string]$WingetId)
    $found = (Get-Command $CommandName -ErrorAction SilentlyContinue) -or ($CheckPath -and (Test-Path $CheckPath))
    if ($found) {
        Write-Host "[ok] $WingetId already installed." -ForegroundColor Green
    } else {
        Write-Host "[install] Installing $WingetId..." -ForegroundColor Yellow
        winget install --id $WingetId -e --accept-source-agreements --accept-package-agreements --silent
    }
}

Ensure-WingetTool "C:\Python311\python.exe" "python3.11" "Python.Python.3.11"
Ensure-WingetTool "C:\Program Files\Tesseract-OCR\tesseract.exe" "tesseract" "UB-Mannheim.TesseractOCR"
Ensure-WingetTool "C:\Program Files\LibreOffice\program\soffice.exe" "soffice" "TheDocumentFoundation.LibreOffice"
Ensure-WingetTool "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" "ollama" "Ollama.Ollama"
Ensure-WingetTool "C:\Program Files\Git\cmd\git.exe" "git" "Git.Git"

# 3. Create Python 3.11 virtual environment on D:
if (-not (Test-Path $VenvPython)) {
    Write-Host "[venv] Creating $VenvDir..." -ForegroundColor Yellow
    if (Test-Path "C:\Python311\python.exe") {
        & "C:\Python311\python.exe" -m venv $VenvDir
    } else {
        py -3.11 -m venv $VenvDir
    }
} else {
    Write-Host "[ok] Virtual environment already exists at $VenvDir" -ForegroundColor Green
}

# 4. Install CPU-only PyTorch first, then pinned dependencies
Write-Host "[pip] Upgrading pip and installing dependencies..." -ForegroundColor Yellow
& $VenvPython -m pip install --upgrade pip
& $VenvPython -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
& $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements.txt") --extra-index-url https://download.pytorch.org/whl/cpu

# 5. Pull Ollama model (requires Ollama running)
$OllamaExe = (Get-Command ollama -ErrorAction SilentlyContinue).Source
if (-not $OllamaExe) {
    $OllamaExe = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
}
if (Test-Path $OllamaExe) {
    Write-Host "[ollama] Pulling $OllamaModel into $OllamaModelsDir..." -ForegroundColor Yellow
    & $OllamaExe pull $OllamaModel
} else {
    Write-Host "[warn] Ollama binary not found. Reopen PowerShell and run: ollama pull $OllamaModel" -ForegroundColor Yellow
}

# 6. Download embedding + Whisper models into D:\OfflineRAG\models
Write-Host "[models] Running scripts/download_models.py..." -ForegroundColor Yellow
Push-Location $RepoRoot
try {
    & $VenvPython scripts/download_models.py
} finally {
    Pop-Location
}

Write-Host "=== Setup Complete ===" -ForegroundColor Green
Write-Host "Launch the app anytime offline with: .\scripts\run.ps1"
