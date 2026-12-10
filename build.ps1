param(
    [switch]$PtxOnly,
    [string]$WslDistro = ""
)

$ErrorActionPreference = "Stop"

$Root = $PSScriptRoot
$SrcDir = Join-Path $Root "src"
$KernelCu = Join-Path $SrcDir "kernels.cu"
$MainCpp = Join-Path $SrcDir "main.cpp"
$OutExe = Join-Path $Root "qwen4-hyper.exe"
$OutObj = Join-Path $Root "main.obj"

if ($PtxOnly) {
    $OutKernel = Join-Path $Root "qwen4_kernels.ptx"
    $NvccArchArgs = @("-arch=compute_75", "-O3", "--use_fast_math", "-ptx")
} else {
    $OutKernel = Join-Path $Root "qwen4_kernels.fatbin"
    $NvccArchArgs = @(
        "-gencode", "arch=compute_75,code=sm_75",
        "-gencode", "arch=compute_80,code=sm_80",
        "-gencode", "arch=compute_86,code=sm_86",
        "-gencode", "arch=compute_89,code=sm_89",
        "-gencode", "arch=compute_89,code=compute_89",
        "-O3", "--use_fast_math", "-fatbin"
    )
}

# ---- [1/2] Locate nvcc (Windows native first, WSL fallback) ----
$WinNvcc = $null
$cmdNvcc = Get-Command nvcc -ErrorAction SilentlyContinue
if ($cmdNvcc) {
    $WinNvcc = $cmdNvcc.Source
} elseif ($env:CUDA_PATH) {
    $cand = Join-Path $env:CUDA_PATH "bin\nvcc.exe"
    if (Test-Path $cand) { $WinNvcc = $cand }
}

if ($WinNvcc) {
    Write-Host "[1/2] Compiling CUDA kernels via Windows nvcc ($WinNvcc)..."
    & $WinNvcc @NvccArchArgs $KernelCu -o $OutKernel
    if ($LASTEXITCODE -ne 0) { throw "Windows nvcc failed (exit code $LASTEXITCODE)" }
} else {
    $wslExe = Get-Command wsl -ErrorAction SilentlyContinue
    if (-not $wslExe) {
        throw "nvcc not found in PATH or CUDA_PATH, and WSL is not available. Install CUDA Toolkit on Windows or in WSL."
    }
    $wslPrefix = @()
    if ($WslDistro -ne "") {
        $wslPrefix = @("-d", $WslDistro)
    } else {
        # Prefer default WSL distro if it has nvcc, otherwise try Ubuntu-24.04
        $hasDefault = $false
        try {
            & wsl -- bash -c "command -v nvcc >/dev/null 2>&1"
            if ($LASTEXITCODE -eq 0) { $hasDefault = $true }
        } catch {}
        if (-not $hasDefault) {
            $wslPrefix = @("-d", "Ubuntu-24.04")
        }
    }

    $driveLetter = $Root.Substring(0, 1).ToLower()
    $relUnix = $Root.Substring(2).Replace("\", "/")
    $wslRoot = "/mnt/$driveLetter$relUnix"
    $wslKernelCu = "$wslRoot/src/kernels.cu"
    $wslOutKernel = if ($PtxOnly) { "$wslRoot/qwen4_kernels.ptx" } else { "$wslRoot/qwen4_kernels.fatbin" }
    $nvccArgStr = ($NvccArchArgs -join " ")

    Write-Host "[1/2] Compiling CUDA kernels via WSL nvcc ($($wslPrefix -join ' '))..."
    & wsl @wslPrefix -- bash -c "nvcc $nvccArgStr '$wslKernelCu' -o '$wslOutKernel'"
    if ($LASTEXITCODE -ne 0) { throw "WSL nvcc failed (exit code $LASTEXITCODE)" }
}

# ---- [2/2] Locate Visual Studio vcvars64.bat ----
$vcvars = $null
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
    $vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($vsInstall) {
        $cand = Join-Path $vsInstall "VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path $cand) { $vcvars = $cand }
    }
}
if (-not $vcvars) {
    $fallbacks = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
    )
    foreach ($f in $fallbacks) {
        if (Test-Path $f) { $vcvars = $f; break }
    }
}
if (-not $vcvars) {
    throw "Could not locate Visual Studio vcvars64.bat. Install Visual Studio 2022 Build Tools (Desktop development with C++)."
}

Write-Host "[2/2] Compiling Windows native host (MSVC AVX2 + LTCG)..."
$clCmd = "`"$vcvars`" && cl /nologo /utf-8 /O2 /Oi /Ot /fp:fast /GL /arch:AVX2 /EHsc /std:c++20 /D_CRT_SECURE_NO_WARNINGS /Fe:`"$OutExe`" /Fo:`"$OutObj`" `"$MainCpp`" /link /LTCG"
cmd /c $clCmd
if ($LASTEXITCODE -ne 0) { throw "cl.exe failed (exit code $LASTEXITCODE)" }

if (Test-Path $OutObj) { Remove-Item $OutObj -Force }

Write-Host "Build succeeded:"
Write-Host "  Host binary : $OutExe"
Write-Host "  CUDA kernel : $OutKernel"
