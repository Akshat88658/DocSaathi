# Production local launcher for Offline Multimodal RAG (Project ID: PCSE28-005)
# Builds frontend/dist if missing and serves BOTH the React UI and FastAPI API on ONE port.
#
# Localhost only (default):
#   .\scripts\run.ps1
#
# Optional password-protected LAN mode:
#   .\scripts\run.ps1 -Lan
#   (prompts for a password; prints Windows Firewall instructions WITHOUT changing your firewall)
#
# Legacy Streamlit UI (still working during transition):
#   .\scripts\run.ps1 -Streamlit

param(
    [string]$BaseDir = "D:\OfflineRAG",
    [string]$OllamaModelsDir = "D:\ollama_models",
    [int]$Port = 8000,
    [switch]$Lan,
    [string]$Password = "",
    [switch]$RebuildFrontend,
    [switch]$Streamlit
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$VenvPython = Join-Path $BaseDir ".venv\Scripts\python.exe"
$FrontendDir = Join-Path $RepoRoot "frontend"
$DistIndex = Join-Path $FrontendDir "dist\index.html"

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

    if ($Streamlit) {
        Write-Host "[ui] Starting legacy Streamlit UI on http://127.0.0.1:8501 ..." -ForegroundColor Green
        & $VenvPython -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
        exit $LASTEXITCODE
    }

    # Build React frontend if dist/ does not exist yet or -RebuildFrontend is set
    if ($RebuildFrontend -or -not (Test-Path $DistIndex)) {
        Write-Host "[build] Building React frontend (frontend/dist)..." -ForegroundColor Yellow
        Push-Location $FrontendDir
        try {
            if (-not (Test-Path "node_modules")) {
                npm install --cache (Join-Path $BaseDir "npm_cache") --no-audit --no-fund
            }
            npm run build
        } finally {
            Pop-Location
        }
    }

    $BindHost = "127.0.0.1"
    if ($Lan) {
        $BindHost = "0.0.0.0"
        if (-not $Password) {
            $secure = Read-Host -Prompt "Enter a LAN access password (required for -Lan mode)" -AsSecureString
            $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
            try {
                $Password = [Runtime.InteropServices.Marshal]::PtrToStringAuto($bstr)
            } finally {
                [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
            }
        }
        if (-not $Password -or $Password.Trim().Length -lt 6) {
            throw "LAN mode requires a password of at least 6 characters."
        }
        $env:RAG_LAN_PASSWORD = $Password.Trim()
        Write-Host ""
        Write-Host "[LAN MODE] Password protection is ENABLED (X-API-Password)." -ForegroundColor Yellow
        Write-Host "This script does NOT modify Windows Firewall." -ForegroundColor Yellow
        Write-Host "If other devices on your local Wi-Fi cannot connect, run this ONCE in an Admin PowerShell:" -ForegroundColor Cyan
        Write-Host "  New-NetFirewallRule -DisplayName 'OfflineRAG LAN $Port' -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow -Profile Private" -ForegroundColor White
        Write-Host "To remove it later:" -ForegroundColor Cyan
        Write-Host "  Remove-NetFirewallRule -DisplayName 'OfflineRAG LAN $Port'" -ForegroundColor White
        Write-Host ""
    } else {
        Remove-Item Env:RAG_LAN_PASSWORD -ErrorAction SilentlyContinue
    }

    Write-Host "[server] Starting Offline Multimodal RAG at http://$BindHost`:$Port ..." -ForegroundColor Green
    if ($BindHost -eq "127.0.0.1") {
        Write-Host "Open http://127.0.0.1:$Port in your browser." -ForegroundColor Cyan
    }
    & $VenvPython -m uvicorn backend.main:app --host $BindHost --port $Port
} finally {
    Pop-Location
}
