# Build the Windows (x64) NSIS installer for DeepSeek-OCR-2 Client.
#
# Usage:
#   .\scripts\build-release.ps1
#
# Downloads the uv version pinned in scripts\download-uv.ps1, installs Node
# dependencies from package-lock.json (npm ci) and runs scripts\dist.js --win.
# Output: dist\DeepSeek-OCR-2-Client-<version>-win-x64.exe and dist\SHA256SUMS.txt.
# Older releases already in dist\ are kept. Nothing is published.
# dist.js refuses to build from a working tree with uncommitted or untracked files
# (the installer would claim a commit it does not match). For testing only, set
# $env:DEEPSEEK_OCR_ALLOW_DIRTY_BUILD = "1"; the packaged package.json then
# records "gitDirty": true.

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir

# Native commands do not throw on failure; stop on a non-zero exit code.
function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Description,
        [Parameter(Mandatory = $true)][scriptblock]$Command
    )
    $global:LASTEXITCODE = 0
    & $Command
    if ($LASTEXITCODE -ne 0) {
        Write-Error "$Description failed with exit code $LASTEXITCODE."
        exit $LASTEXITCODE
    }
}

function Test-SymlinkPrivilege {
    $TempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("deepseek-ocr-symlink-test-" + [guid]::NewGuid().ToString("N"))
    $TargetFile = Join-Path $TempRoot "target.txt"
    $LinkFile = Join-Path $TempRoot "link.txt"

    New-Item -ItemType Directory -Path $TempRoot -Force | Out-Null
    Set-Content -Path $TargetFile -Value "symlink-test"

    try {
        New-Item -ItemType SymbolicLink -Path $LinkFile -Target $TargetFile -ErrorAction Stop | Out-Null
        return $true
    } catch {
        return $false
    } finally {
        Remove-Item -Path $TempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "=============================================="
Write-Host "  DeepSeek-OCR-2 Client release build (Windows)"
Write-Host "=============================================="
Write-Host ""
Write-Host "Project root: $ProjectRoot"
Write-Host ""

Set-Location $ProjectRoot

Write-Host "=== Preflight: Checking symbolic link privilege ==="
$DistArgs = @("--win")
if (Test-SymlinkPrivilege) {
    Write-Host "Symlink creation is available."
} else {
    Write-Host "Symlink creation is NOT available (enable Developer Mode or run as administrator)."
    Write-Host "Using compatibility mode to avoid the winCodeSign extraction."
    Write-Host "Compatibility tradeoff: the app EXE keeps Electron's icon and version metadata."
    $DistArgs += @("-c.win.signAndEditExecutable=false", "-c.win.verifyUpdateCodeSignature=false")
}
Write-Host ""

Write-Host "=== Step 1/3: Staging the pinned uv runtime binary ==="
Invoke-Checked "download-uv.ps1" { & "$ScriptDir\download-uv.ps1" }
Write-Host ""

Write-Host "=== Step 2/3: Installing Node dependencies from package-lock.json (npm ci) ==="
Invoke-Checked "npm ci" { npm ci }
Write-Host ""

Write-Host "=== Step 3/3: Building the NSIS installer (node scripts\dist.js $($DistArgs -join ' ')) ==="
if (-not $env:CSC_IDENTITY_AUTO_DISCOVERY) {
    $env:CSC_IDENTITY_AUTO_DISCOVERY = "false"
}
Invoke-Checked "scripts\dist.js" { node "$ScriptDir\dist.js" @DistArgs }
Write-Host ""

$DistDir = Join-Path $ProjectRoot "dist"
$Installer = Get-ChildItem -Path $DistDir -Filter "DeepSeek-OCR-2-Client-*-win-*.exe" -File -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1

Write-Host "=============================================="
Write-Host "  Build complete"
Write-Host "=============================================="
if ($Installer) {
    $SizeMB = [math]::Round($Installer.Length / 1MB, 1)
    Write-Host "Installer: $($Installer.FullName)"
    Write-Host "Size: $SizeMB MB"
    Write-Host "Checksums: $(Join-Path $DistDir 'SHA256SUMS.txt')"
} else {
    Write-Error "Installer not found in dist\. Check the build log."
    exit 1
}
