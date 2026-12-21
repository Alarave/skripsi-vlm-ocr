param(
    [ValidateSet("all", "nb03", "nb04", "e2", "yolo", "qwen-zeroshot", "qwen-qlora")]
    [string]$Suite = "all",
    [switch]$Install,
    [switch]$NoInstall,
    [switch]$SkipDone,
    [switch]$DryRun,
    [int]$Timeout = 0
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvDir = Join-Path $PSScriptRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
        Write-Host "[ERROR] Python tidak ditemukan di PATH. Install Python 3.10-3.12 terlebih dahulu."
        exit 1
    }
    Write-Host "[setup] Membuat virtual environment .venv..."
    python -m venv $venvDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$needMarkers = @()
if ($Suite -in @("e2", "yolo", "nb03", "all")) {
    $needMarkers += (Join-Path $venvDir ".deps_ready_nb03")
}
if ($Suite -in @("qwen-zeroshot", "qwen-qlora", "nb04", "all")) {
    $needMarkers += (Join-Path $venvDir ".deps_ready_nb04")
}
$missingMarker = $needMarkers | Where-Object { -not (Test-Path $_) }

$pyArgs = @("run_all.py", "--suite", $Suite, "--timeout", "$Timeout")
if ($SkipDone) { $pyArgs += "--skip-done" }
if ($DryRun) { $pyArgs += "--dry-run" }

if ($Install -or (-not $NoInstall -and -not $DryRun -and $missingMarker)) {
    $pyArgs += "--install"
}

& $venvPython @pyArgs
$rc = $LASTEXITCODE

if ($rc -eq 0 -and ($pyArgs -contains "--install")) {
    foreach ($m in $needMarkers) {
        New-Item -ItemType File -Force -Path $m | Out-Null
    }
}

exit $rc
