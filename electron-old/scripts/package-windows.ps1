<#
.SYNOPSIS
Build and package PixelMaster Studio (NSIS installer, portable ZIP, and headless CLI ZIP) on Windows x64.

.DESCRIPTION
Runs standalone locally or inside GitHub Actions (`windows-latest`). Handles MSVC/vcpkg/LLVM
discovery, optional Hugging Face model bundling, Rust release builds (`pm-napi`, `pm-sdk-cli`,
`pm-sdk-capi`), ONNX Runtime + vcpkg DLL bundling, Electron typecheck/tests/build,
`electron-builder@25 --win --x64`, and headless CLI archiving.
#>
[CmdletBinding()]
param(
    [string]$Version = "",
    [switch]$RequireValidVersion,
    [switch]$BundleModels,
    [string]$ModelRepo = $(if ($env:HF_MODEL_REPO) { $env:HF_MODEL_REPO } else { "chocotan2026/pixelmaster" }),
    [string]$RustTarget = "x86_64-pc-windows-msvc",
    [ValidateSet("x64")]
    [string]$Arch = "x64",
    [switch]$InstallNativeDeps,
    [switch]$SkipInstallDeps,
    [switch]$SkipChecks,
    [switch]$KeepManifestEdits
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
if (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) {
    $PSNativeCommandUseErrorActionPreference = $true
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Script:BackupDir = $null

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Label,
        [Parameter(Mandatory = $true)]
        [scriptblock]$Action
    )
    Write-Host "==> $Label"
    $global:LASTEXITCODE = 0
    & $Action
    if ($LASTEXITCODE -ne 0) {
        throw "$Label failed with exit code $LASTEXITCODE"
    }
}

function Resolve-PythonExe {
    foreach ($name in @("python", "python3")) {
        $cmds = @(Get-Command $name -All -ErrorAction SilentlyContinue)
        foreach ($cmd in $cmds) {
            if (-not $cmd.Source) { continue }
            if ($cmd.Source -like "*\WindowsApps\*") { continue }
            try {
                & $cmd.Source -c "import sys; print(sys.executable)" *> $null
                if ($LASTEXITCODE -eq 0) {
                    return $cmd.Source
                }
            } catch {
                continue
            }
        }
    }
    throw "Python 3 executable not found in PATH. Install Python 3.10+ (outside WindowsApps alias)."
}

function Import-MsvcEnvIfNeeded {
    if ($env:VCToolsInstallDir -and (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        return
    }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) {
        throw "MSVC toolchain not active and vswhere.exe was not found. Open a VS Developer Prompt or install VS Build Tools."
    }
    $vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsInstall) {
        throw "Visual Studio C++ x64 build tools were not found via vswhere."
    }
    $vcVars = Join-Path $vsInstall "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $vcVars)) {
        throw "vcvars64.bat not found at $vcVars"
    }
    Write-Host "==> Importing MSVC x64 developer environment from $vcVars"
    $dump = & cmd.exe /d /s /c "call `"$vcVars`" >nul 2>&1 && set"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to initialize MSVC environment via $vcVars"
    }
    foreach ($line in $dump) {
        $idx = $line.IndexOf("=")
        if ($idx -gt 0) {
            $k = $line.Substring(0, $idx)
            $v = $line.Substring($idx + 1)
            [Environment]::SetEnvironmentVariable($k, $v, "Process")
        }
    }
}

function Initialize-WindowsToolchain {
    param([string]$Triplet)

    foreach ($tool in @("cargo", "node", "pnpm")) {
        if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
            throw "Required build tool '$tool' not found in PATH."
        }
    }

    Import-MsvcEnvIfNeeded

    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
        if ($InstallNativeDeps -and (Get-Command choco -ErrorAction SilentlyContinue)) {
            Invoke-Checked "Install cmake via Chocolatey" { choco install cmake --installargs "ADD_CMAKE_TO_PATH=System" -y --no-progress }
            $env:PATH = "C:\Program Files\CMake\bin;$env:PATH"
        } else {
            throw "cmake not found in PATH (pass -InstallNativeDeps or install CMake)."
        }
    }

    if (-not (Get-Command nasm -ErrorAction SilentlyContinue)) {
        if ($InstallNativeDeps -and (Get-Command choco -ErrorAction SilentlyContinue)) {
            Invoke-Checked "Install nasm via Chocolatey" { choco install nasm -y --no-progress }
            $env:PATH = "C:\Program Files\NASM;$env:PATH"
        } else {
            throw "nasm not found in PATH (pass -InstallNativeDeps or install NASM)."
        }
    }

    $vcpkgRoot = @(
        $env:VCPKG_ROOT,
        $env:VCPKG_INSTALLATION_ROOT,
        "C:\vcpkg",
        (Join-Path $env:USERPROFILE "vcpkg")
    ) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

    if (-not $vcpkgRoot) {
        throw "vcpkg installation not found (checked VCPKG_ROOT, VCPKG_INSTALLATION_ROOT, C:\vcpkg)."
    }

    $installed = Join-Path $vcpkgRoot "installed\$Triplet"
    $turboLib = Join-Path $installed "lib\turbojpeg.lib"
    $turboDll = Join-Path $installed "bin\turbojpeg.dll"
    if (-not ((Test-Path $turboLib) -and (Test-Path $turboDll))) {
        $vcpkgExe = Join-Path $vcpkgRoot "vcpkg.exe"
        if ($InstallNativeDeps -and (Test-Path $vcpkgExe)) {
            Invoke-Checked "Install vcpkg native dependencies ($Triplet)" {
                & $vcpkgExe --vcpkg-root $vcpkgRoot install "libjpeg-turbo[turbojpeg]:$Triplet"
            }
        } else {
            throw "Missing TurboJPEG under $installed. Install it via vcpkg or pass -InstallNativeDeps."
        }
    }

    if (-not (Test-Path $turboLib)) { throw "TurboJPEG import library is missing: $turboLib" }
    if (-not (Test-Path $turboDll)) { throw "TurboJPEG runtime DLL is missing: $turboDll" }

    $env:VCPKG_ROOT = $vcpkgRoot
    $env:VCPKG_DEFAULT_TRIPLET = $Triplet
    $librawDir = & $PythonExe (Join-Path $RepoRoot 'scripts\prepare-libraw.py')
    if ($LASTEXITCODE -ne 0 -or -not $librawDir) { throw 'LibRaw SDK preparation failed' }
    $env:LIBRAW_DIR = $librawDir.Trim()
    $env:PATH = "$env:LIBRAW_DIR\bin;$env:PATH"
    $env:TURBOJPEG_SOURCE = "explicit"
    $env:TURBOJPEG_LIB_DIR = Join-Path $installed "lib"
    $env:TURBOJPEG_INCLUDE_DIR = Join-Path $installed "include"
    $env:TURBOJPEG_DYNAMIC = "1"

    $vcpkgBin = Join-Path $installed "bin"
    if ($env:PATH -notlike "*$vcpkgBin*") {
        $env:PATH = "$vcpkgBin;$env:PATH"
    }

    $libclangCandidates = @($env:LIBCLANG_PATH, "C:\Program Files\LLVM\bin") | Where-Object { $_ }
    $libclangDir = $libclangCandidates | Where-Object { Test-Path (Join-Path $_ "libclang.dll") } | Select-Object -First 1
    if (-not $libclangDir) {
        throw "LLVM libclang.dll not found (set LIBCLANG_PATH or install LLVM to C:\Program Files\LLVM)."
    }
    $env:LIBCLANG_PATH = $libclangDir

    if ($env:VCToolsInstallDir) {
        $msvcLink = Join-Path $env:VCToolsInstallDir "bin\Hostx64\x64\link.exe"
        if (-not (Test-Path $msvcLink)) {
            throw "MSVC linker not found: $msvcLink"
        }
        $targetEnvSuffix = ($RustTarget.ToUpperInvariant() -replace "-", "_")
        [Environment]::SetEnvironmentVariable("CARGO_TARGET_${targetEnvSuffix}_LINKER", $msvcLink, "Process")
    }
}

$PythonExe = Resolve-PythonExe
if ($RustTarget -ne 'x86_64-pc-windows-msvc') { throw 'The bundled LibRaw SDK requires Windows x64 MSVC' }
$Triplet = "$Arch-windows"
Initialize-WindowsToolchain -Triplet $Triplet

$NativeDir = Join-Path $RepoRoot "electron\native"
$ReleaseDir = Join-Path $RepoRoot "electron\release"
$TargetRoot = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $RepoRoot "rust\target" }
$BinDir = Join-Path $TargetRoot "$RustTarget\release"

Push-Location $RepoRoot
try {
    $Script:BackupDir = Join-Path $RepoRoot "ml\build\.pkg-backup-$([guid]::NewGuid())"
    $prepArgs = @(
        "scripts\prepare_release_bundle.py",
        "--backup-dir", $Script:BackupDir,
        "--print-version"
    )
    if ($Version) { $prepArgs += @("--sync-version", $Version) }
    if ($RequireValidVersion) { $prepArgs += "--require-valid-version" }
    if ($env:GITHUB_ENV) { $prepArgs += @("--github-env", $env:GITHUB_ENV) }

    Write-Host "==> Preparing release metadata (BundleModels=$BundleModels)"
    $ReleaseVersion = (& $PythonExe @prepArgs).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $ReleaseVersion) {
        throw "Failed to prepare release bundle metadata"
    }
    Write-Host "    Release version: $ReleaseVersion"

    if (Test-Path $ReleaseDir) {
        Remove-Item -Recurse -Force $ReleaseDir
    }
    if (Test-Path $NativeDir) {
        Get-ChildItem -Path $NativeDir -File -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '\.(node|dll|dylib|so(\..+)?)$' } |
            Remove-Item -Force
    }

    Invoke-Checked "Build Rust N-API addon, headless CLI and C API ($RustTarget)" {
        cargo build --locked --release --manifest-path rust\Cargo.toml --target $RustTarget -p pm-napi -p pm-sdk-cli -p pm-sdk-capi
    }

    $env:CARGO_BUILD_TARGET = $RustTarget
    Invoke-Checked "Copy native addon" {
        node electron\scripts\copy-napi.cjs
    }

    Invoke-Checked "Bundle ONNX Runtime alongside native addon" {
        & $PythonExe scripts\fetch-ort-runtime.py --platform windows --out electron\native
    }

    Invoke-Checked "Bundle LibRaw, TurboJPEG and MSVC runtimes alongside native addon" {
        & $PythonExe scripts\bundle-native-deps.py --platform windows --binary electron\native\pm_napi.node --out electron\native
    }

    if (-not $SkipInstallDeps) {
        Invoke-Checked "Install Electron dependencies" {
            pnpm --dir electron install --frozen-lockfile
        }
    }

    if (-not $SkipChecks) {
        Invoke-Checked "Typecheck Electron" { pnpm --dir electron run typecheck }
        Invoke-Checked "Test Electron" { pnpm --dir electron run test }
    }

    Invoke-Checked "Build Electron UI" {
        pnpm --dir electron run build
    }

    if ($BundleModels) {
        Invoke-Checked "Stage and verify approved model resources" {
            & $PythonExe scripts\prepare_release_bundle.py --backup-dir (Join-Path $Script:BackupDir "bundle") `
                --bundle-models --model-repo $ModelRepo
        }
    }

    Push-Location (Join-Path $RepoRoot "electron")
    try {
        Invoke-Checked "Package Electron Windows installers (--win --$Arch)" {
            npx --yes electron-builder@25 --win "--$Arch" --publish never
        }
    } finally {
        Pop-Location
    }

    $CliStage = Join-Path $ReleaseDir "cli"
    $CliZipPath = Join-Path $ReleaseDir "PixelMaster-CLI-$ReleaseVersion-windows-$Arch.zip"
    New-Item -ItemType Directory -Force -Path $CliStage | Out-Null

    $CliExeSrc = Join-Path $BinDir "pixelmaster.exe"
    if (-not (Test-Path $CliExeSrc)) {
        throw "Built CLI binary missing: $CliExeSrc"
    }
    Copy-Item $CliExeSrc $CliStage

    $NativeDlls = @(Get-ChildItem -Path (Join-Path $NativeDir "*.dll") -File -ErrorAction SilentlyContinue)
    foreach ($dll in $NativeDlls) {
        Copy-Item $dll.FullName $CliStage
    }

    $CliExeStaged = Join-Path $CliStage "pixelmaster.exe"
    Invoke-Checked "Bundle native DLLs for headless CLI" {
        & $PythonExe scripts\bundle-native-deps.py --platform windows --binary $CliExeStaged --out $CliStage
    }

    Write-Host "==> Creating headless CLI archive: $CliZipPath"
    Compress-Archive -Path "$CliStage\*" -DestinationPath $CliZipPath -Force
    Remove-Item -Recurse -Force $CliStage

    $ExeArtifacts = @(Get-ChildItem -Path (Join-Path $ReleaseDir "*.exe") -File -ErrorAction SilentlyContinue)
    $AppZipArtifacts = @(Get-ChildItem -Path (Join-Path $ReleaseDir "*.zip") -File -ErrorAction SilentlyContinue | Where-Object { $_.FullName -ne $CliZipPath })

    if ($ExeArtifacts.Count -eq 0) { throw "Missing NSIS installer (.exe) in $ReleaseDir" }
    if ($AppZipArtifacts.Count -eq 0) { throw "Missing portable desktop ZIP in $ReleaseDir" }
    if (-not (Test-Path $CliZipPath)) { throw "Missing headless CLI ZIP: $CliZipPath" }

    Write-Host "==> Windows packaging complete. Artifacts in ${ReleaseDir}:"
    Get-ChildItem -Path $ReleaseDir -File | Sort-Object Name | Format-Table Name, Length
} finally {
    if ($Script:BackupDir -and (Test-Path $Script:BackupDir)) {
        $restoreDir = if ($KeepManifestEdits) { Join-Path $Script:BackupDir "bundle" } else { $Script:BackupDir }
        if (Test-Path $restoreDir) {
            Invoke-Checked "Restore package manifests from $restoreDir" {
                & $PythonExe (Join-Path $RepoRoot "scripts\prepare_release_bundle.py") --restore-dir $restoreDir
            }
        }
        Remove-Item -Recurse -Force $Script:BackupDir
    }
    Pop-Location
}
