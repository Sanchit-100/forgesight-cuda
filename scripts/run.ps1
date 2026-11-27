param(
  [string]$BuildDir = "build",
  [string]$Output = ("results\run_" + (Get-Date -Format "yyyyMMdd_HHmmss")),
  [int]$Count = 256,
  [int]$Width = 256,
  [int]$Height = 256,
  [int]$BatchSize = 32,
  [int]$PreviewCount = 9
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$exe = Join-Path $BuildDir "forgesight.exe"
$dataset = "data\surfaces-$Count-$($Width)x$Height-seed42"
if (-not (Test-Path -LiteralPath $exe)) {
  throw "Build the CUDA application first using scripts\build.ps1."
}
if (Test-Path -LiteralPath $Output) {
  throw "Refusing to overwrite $Output; choose a fresh results directory."
}
New-Item -ItemType Directory -Path $Output | Out-Null
function Invoke-Logged {
  param([string]$Executable, [string[]]$Arguments, [string]$Log)
  $command = '"' + $Executable + '" ' +
    (($Arguments | ForEach-Object { '"' + $_ + '"' }) -join " ")
  Add-Content -LiteralPath (Join-Path $Output "commands.txt") -Value $command
  Write-Output $command
  & $Executable @Arguments 2>&1 | Tee-Object -FilePath (Join-Path $Output $Log)
  if ($LASTEXITCODE -ne 0) {
    throw "$Executable failed (exit $LASTEXITCODE). See $Log."
  }
}
Invoke-Logged -Executable "ctest" `
  -Arguments @("--test-dir", $BuildDir, "--output-on-failure") -Log "tests.log"
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
  & nvidia-smi | Out-File -FilePath (Join-Path $Output "environment.log") -Encoding utf8
  if ($LASTEXITCODE -ne 0) { throw "nvidia-smi failed." }
}
if (-not (Test-Path -LiteralPath $dataset)) {
  Invoke-Logged -Executable $exe `
    -Arguments @("generate", "--output", $dataset, "--count", "$Count",
                 "--width", "$Width", "--height", "$Height", "--seed", "42") `
    -Log "generate.log"
} else {
  "Reusing dataset: $dataset" | Out-File `
    -FilePath (Join-Path $Output "generate.log") -Encoding utf8
}
$manifest = Import-Csv -LiteralPath (Join-Path $dataset "manifest.csv")
$images = @(Get-ChildItem -LiteralPath $dataset -File -Filter "*.pgm")
if ($images.Count -ne $Count -or $manifest.Count -ne $Count -or
    @($manifest | Where-Object {
      $_.width -ne "$Width" -or $_.height -ne "$Height" -or $_.seed -ne "42"
    }).Count -ne 0) {
  throw "Existing dataset does not match the requested count/dimensions/seed."
}
Copy-Item -LiteralPath (Join-Path $dataset "manifest.csv") `
  -Destination (Join-Path $Output "dataset_manifest.csv")
$inspection = Join-Path $Output "inspection"
Invoke-Logged -Executable $exe `
  -Arguments @("inspect", "--input", $dataset, "--output", $inspection,
               "--batch-size", "$BatchSize", "--preview-count", "$PreviewCount",
               "--verify") -Log "inspect.log"
$summary = Get-Content -LiteralPath (Join-Path $inspection "summary.json") -Raw |
  ConvertFrom-Json
if ($summary.images -ne $Count -or -not $summary.verification.enabled -or
    $summary.verification.mask_mismatches -ne 0) {
  throw "Inspection did not verify the requested dataset."
}
Write-Output "Evidence ready: $(Join-Path $inspection 'report.html')"
