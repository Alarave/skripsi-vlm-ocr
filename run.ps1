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
$markerFile = Join-Path $venvDir ".deps_ready"

if (-not (Test-Path $venvPython)) {
    Write-Host "[setup] Membuat virtual environment .venv..."
    python -m venv $venvDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$pyArgs = @("run_all.py", "--suite", $Suite, "--timeout", "$Timeout")
if ($SkipDone) { $pyArgs += "--skip-done" }
if ($DryRun) { $pyArgs += "--dry-run" }

if ($Install -or (-not $NoInstall -and -not $DryRun -and -not (Test-Path $markerFile))) {
    $pyArgs += "--install"
}

& $venvPython @pyArgs
$rc = $LASTEXITCODE

if ($rc -eq 0 -and ($pyArgs -contains "--install")) {
    New-Item -ItemType File -Force -Path $markerFile | Out-Null
}

exit $rc
