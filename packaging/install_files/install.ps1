# Installs Transcriber for the current user (no administrator rights needed): the program, Desktop + Start menu shortcuts, the speech model,
# and - if you say yes - Ollama with a notes model that suits this PC.
param(
    [switch]$Yes,                # answer yes to every question (unattended install)
    [switch]$NoOllama,           # don't install Ollama / the notes model
    [switch]$NoModels,           # don't download the speech model now (it then downloads on the first start)
    [string]$TestRoot = ""       # for automated tests only: install under this folder instead of the real profile
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"            # (PowerShell's own progress bar makes downloads many times slower)

function Ask($question) {
    if ($Yes) { return $true }
    $a = Read-Host "$question (Y/n)"
    return ($a -notmatch "^[nN]")
}

$src = Join-Path $PSScriptRoot "Transcriber"
if (-not (Test-Path (Join-Path $src "Transcriber.exe"))) { Write-Host "Transcriber.exe not found next to this installer. Extract the whole zip first." -ForegroundColor Red; exit 1 }
$dest = Join-Path $env:LOCALAPPDATA "Programs\Transcriber"
if ($TestRoot) { $dest = Join-Path $TestRoot "Programs\Transcriber" }

# ---- 1. the program --------------------------------------------------------------------------------------------------
if (-not $TestRoot) { Get-Process -Name "Transcriber" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue }
Start-Sleep -Milliseconds 800
Write-Host "Installing Transcriber to $dest ..."
if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
New-Item -ItemType Directory -Force -Path $dest | Out-Null
Copy-Item -Recurse -Force (Join-Path $src "*") $dest
Copy-Item -Force (Join-Path $PSScriptRoot "Uninstall Transcriber.bat") $dest
Copy-Item -Force (Join-Path $PSScriptRoot "uninstall.ps1") $dest
foreach ($f in "README.md", "THIRD_PARTY_NOTICES.md") { if (Test-Path (Join-Path $PSScriptRoot $f)) { Copy-Item -Force (Join-Path $PSScriptRoot $f) $dest } }

$exe = Join-Path $dest "Transcriber.exe"
$ico = Join-Path $dest "_internal\assets\transcriber.ico"
if (-not (Test-Path $ico)) { $ico = $exe }
$shell = New-Object -ComObject WScript.Shell
function New-Shortcut($path, $target, $icon, $desc, $workdir) {
    $s = $shell.CreateShortcut($path)
    $s.TargetPath = $target; $s.IconLocation = $icon; $s.Description = $desc; $s.WorkingDirectory = $workdir
    $s.Save()
}
$desktop = [Environment]::GetFolderPath("Desktop")
$startMenu = Join-Path ([Environment]::GetFolderPath("Programs")) "Transcriber"
if ($TestRoot) { $desktop = Join-Path $TestRoot "Desktop"; $startMenu = Join-Path $TestRoot "StartMenu"; New-Item -ItemType Directory -Force -Path $desktop | Out-Null }
New-Item -ItemType Directory -Force -Path $startMenu | Out-Null
New-Shortcut (Join-Path $desktop "Transcriber.lnk") $exe $ico "Transcriber - record conversations to transcripts" $dest
New-Shortcut (Join-Path $startMenu "Transcriber.lnk") $exe $ico "Transcriber - record conversations to transcripts" $dest
New-Shortcut (Join-Path $startMenu "Uninstall Transcriber.lnk") (Join-Path $dest "Uninstall Transcriber.bat") $exe "Remove Transcriber" $dest
Write-Host "Program installed. Transcriber icons are on your Desktop and in the Start menu." -ForegroundColor Green

# ---- 2. the speech model (about 650 MB, once) ----------------------------------------------------------------------
if (-not $NoModels) {
    Write-Host ""
    Write-Host "Downloading the speech model (about 650 MB, one time)..."
    $progressFile = Join-Path $env:TEMP "transcriber-download.txt"
    Remove-Item -Force $progressFile -ErrorAction SilentlyContinue
    $p = Start-Process -FilePath $exe -ArgumentList "--download-models `"$progressFile`"" -PassThru -WindowStyle Hidden
    $last = ""
    while (-not $p.HasExited) {
        Start-Sleep -Seconds 1
        if (Test-Path $progressFile) {
            $line = (Get-Content $progressFile -Raw -ErrorAction SilentlyContinue)
            if ($line -and $line -ne $last) { Write-Host "  $($line.Trim())"; $last = $line }
        }
    }
    if ($p.ExitCode -eq 0) { Write-Host "Speech model ready." -ForegroundColor Green }
    else { Write-Host "The speech model couldn't be downloaded now ($last). Transcriber will try again when it starts." -ForegroundColor Yellow }
}

# ---- 3. Ollama + a notes model (optional) ---------------------------------------------------------------------------
function Find-Ollama {
    $c = Get-Command ollama -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    foreach ($p in (Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"), (Join-Path $env:ProgramFiles "Ollama\ollama.exe")) { if (Test-Path $p) { return $p } }
    return $null
}
function Test-OllamaServer {
    try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "http://127.0.0.1:11434/api/tags" | Out-Null; return $true } catch { return $false }
}

if (-not $NoOllama -and -not $TestRoot) {
    Write-Host ""
    Write-Host "Meeting notes (bullet points and a summary) are written by a local AI model that runs through Ollama."
    Write-Host "Everything else works without it."
    $ollama = Find-Ollama
    $want = $false
    if ($ollama) { $want = Ask "Ollama is installed. Download the notes model for it now (1-5 GB, depending on this PC)?" }
    else { $want = Ask "Install Ollama (about 1 GB) and a notes model (1-5 GB, depending on this PC)?" }
    if ($want) {
        try {
            if (-not $ollama) {
                $setup = Join-Path $env:TEMP "OllamaSetup.exe"
                Write-Host "Downloading Ollama from ollama.com (about 1 GB)..."
                Invoke-WebRequest -UseBasicParsing "https://ollama.com/download/OllamaSetup.exe" -OutFile $setup
                Write-Host "Installing Ollama..."
                Start-Process -FilePath $setup -ArgumentList "/SP-", "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART" -Wait
                Remove-Item -Force $setup -ErrorAction SilentlyContinue
                $ollama = Find-Ollama
                if (-not $ollama) { throw "Ollama didn't install. Install it yourself from https://ollama.com/download, then use Settings -> Notes LLM -> Set up the LLM in Transcriber." }
            }
            if (-not (Test-OllamaServer)) {
                Start-Process -FilePath $ollama -ArgumentList "serve" -WindowStyle Hidden
                for ($i = 0; $i -lt 40 -and -not (Test-OllamaServer); $i++) { Start-Sleep -Milliseconds 500 }
            }
            $rec = Join-Path $env:TEMP "transcriber-llm.txt"
            Start-Process -FilePath $exe -ArgumentList "--recommend-llm `"$rec`"" -Wait -WindowStyle Hidden
            $lines = Get-Content $rec
            $model = $lines[0].Trim()
            Write-Host "Notes model for this PC: $model ($($lines[1].Trim()))"
            & $ollama pull $model
            if ($LASTEXITCODE -ne 0) { throw "Downloading '$model' failed. Try again later with Settings -> Notes LLM -> Set up the LLM." }
            Write-Host "Notes are ready." -ForegroundColor Green
        } catch {
            Write-Host $_.Exception.Message -ForegroundColor Yellow
            Write-Host "Transcriber is installed anyway; notes can be set up later in Settings -> Notes LLM." -ForegroundColor Yellow
        }
    }
}

Write-Host ""
Write-Host "Transcriber is installed." -ForegroundColor Green
if (-not $TestRoot -and -not $Yes) {
    if (Ask "Start Transcriber now?") { Start-Process $exe -WorkingDirectory $dest }
}
