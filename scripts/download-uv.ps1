# Stage the pinned uv binary in runtime\uv.exe for Windows (x64).
#
# The packaged app uses this uv to install Python and the locked dependencies on
# first launch, so the binary is pinned to one version and verified against
# known SHA-256 digests (of the release archive and of uv.exe itself). A uv
# found on PATH is never used.
#
# Usage:
#   .\scripts\download-uv.ps1
#
# Environment:
#   UV_ARCHIVE=C:\path\uv-x86_64-pc-windows-msvc.zip  use a local copy of the
#                                                     release archive (offline builds); still verified
#   FORCE_UV_DOWNLOAD=1                               replace runtime\uv.exe even if it matches
#
# Keep $UvVersion in sync with "uv_version" in requirements/runtime.json
# (tests/unit/runtime-pins.test.js checks it).

$ErrorActionPreference = "Stop"

$UvVersion = "0.13.13"
$Platform = "x86_64-pc-windows-msvc"
# sha256 of uv-x86_64-pc-windows-msvc.zip from https://github.com/astral-sh/uv/releases/tag/0.13.13
$ExpectedArchiveSha256 = "b656d0fee47bfac6d2656743c74131b248aaadcfa7359fa0b0c05b07d8ed576a"
# sha256 of uv.exe inside the archive
$ExpectedBinarySha256 = "4a12fcdd93f9502ee58f5919c4492c70ceeff9380990f5a8eb296837afa2defd"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Split-Path -Parent $ScriptDir
$RuntimeDir = Join-Path $ProjectRoot "runtime"
$TargetUv = Join-Path $RuntimeDir "uv.exe"

$Arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture
if ("$Arch" -ne "X64") {
    Write-Error "Unsupported build architecture: $Arch. DeepSeek OCR supports x64 Windows PCs."
    exit 1
}

function Get-Sha256([string]$Path) {
    return (Get-FileHash -Algorithm SHA256 -Path $Path).Hash.ToLowerInvariant()
}

function Test-UvVersion([string]$Path) {
    $Reported = (& $Path --version) | Out-String
    $Reported = $Reported.Trim()
    Write-Host $Reported
    if (-not ($Reported -eq "uv $UvVersion" -or $Reported.StartsWith("uv $UvVersion "))) {
        Write-Error "Expected uv $UvVersion, got: $Reported"
        exit 1
    }
}

if (-not (Test-Path $RuntimeDir)) {
    New-Item -ItemType Directory -Path $RuntimeDir -Force | Out-Null
}

if ($env:FORCE_UV_DOWNLOAD -ne "1" -and (Test-Path $TargetUv)) {
    if ((Get-Sha256 $TargetUv) -eq $ExpectedBinarySha256) {
        Write-Host "runtime\uv.exe is already the pinned uv $UvVersion ($Platform)."
        Test-UvVersion $TargetUv
        exit 0
    }
    Write-Host "runtime\uv.exe is not the pinned uv $UvVersion; replacing it."
}

$ArchiveName = "uv-$Platform.zip"
$DownloadUrl = "https://github.com/astral-sh/uv/releases/download/$UvVersion/$ArchiveName"
$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) "uv-download-$([System.Guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path $TempDir -Force | Out-Null

try {
    $ArchivePath = Join-Path $TempDir $ArchiveName
    $ExtractDir = Join-Path $TempDir "extract"

    if ($env:UV_ARCHIVE) {
        Write-Host "Using local archive: $env:UV_ARCHIVE"
        Copy-Item -Path $env:UV_ARCHIVE -Destination $ArchivePath -Force
    }
    else {
        Write-Host "Downloading uv $UvVersion for $Platform..."
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $DownloadUrl -OutFile $ArchivePath -UseBasicParsing
    }

    $ActualArchiveSha256 = Get-Sha256 $ArchivePath
    if ($ActualArchiveSha256 -ne $ExpectedArchiveSha256) {
        Write-Error "Checksum mismatch for ${ArchiveName}: expected $ExpectedArchiveSha256, got $ActualArchiveSha256"
        exit 1
    }

    Expand-Archive -Path $ArchivePath -DestinationPath $ExtractDir -Force
    $UvExe = Join-Path $ExtractDir "uv.exe"
    if (-not (Test-Path $UvExe)) {
        Write-Error "The archive does not contain uv.exe"
        exit 1
    }
    $ActualBinarySha256 = Get-Sha256 $UvExe
    if ($ActualBinarySha256 -ne $ExpectedBinarySha256) {
        Write-Error "Checksum mismatch for uv.exe: expected $ExpectedBinarySha256, got $ActualBinarySha256"
        exit 1
    }

    # Install atomically: a half-copied runtime\uv.exe must never be left behind.
    $Partial = "$TargetUv.partial"
    Copy-Item -Path $UvExe -Destination $Partial -Force
    Move-Item -Path $Partial -Destination $TargetUv -Force

    Write-Host "Staged uv binary: $TargetUv"
    Test-UvVersion $TargetUv
}
finally {
    Remove-Item -Path $TempDir -Recurse -Force -ErrorAction SilentlyContinue
}
