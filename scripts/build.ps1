param(
  [string]$BuildDir = "build",
  [string]$CudaRoot = "",
  [string]$Architectures = "75"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
  throw "Install CMake and add it to PATH."
}
if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) {
  throw "Install Ninja and add it to PATH."
}
$setup = ""
if (-not (Get-Command cl -ErrorAction SilentlyContinue)) {
  $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
  if (-not (Test-Path -LiteralPath $vswhere)) {
    throw "Install Visual Studio C++ Build Tools or use a Developer PowerShell."
  }
  $installation = & $vswhere -latest -products "*" `
    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
    -property installationPath
  if (-not $installation) {
    throw "No Visual Studio C++ toolchain found."
  }
  $setup = 'call "' + $installation +
    '\VC\Auxiliary\Build\vcvars64.bat" >nul && '
}
$cudaOptions = ""
if ($CudaRoot) {
  $env:CUDA_PATH = (Resolve-Path -LiteralPath $CudaRoot).Path
  $cudaOptions = ' -DCUDAToolkit_ROOT="' + $env:CUDA_PATH +
    '" -DCMAKE_CUDA_COMPILER="' + $env:CUDA_PATH + '\bin\nvcc.exe"'
}
$configure = 'cmake -S . -B "' + $BuildDir +
  '" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=cl' +
  ' -DCMAKE_CUDA_ARCHITECTURES="' + $Architectures + '"' + $cudaOptions
& $env:ComSpec /d /c ($setup + $configure +
  ' && cmake --build "' + $BuildDir + '" --parallel 2' +
  ' && ctest --test-dir "' + $BuildDir + '" --output-on-failure')
if ($LASTEXITCODE -ne 0) {
  throw "Build or tests failed (exit $LASTEXITCODE)."
}
