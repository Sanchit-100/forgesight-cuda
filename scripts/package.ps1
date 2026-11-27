param(
  [string]$Results = "results",
  [string]$Archive = "artifacts\forgesight-execution.zip"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path -LiteralPath $Results -PathType Container)) {
  throw "Results directory does not exist: $Results"
}
if (Test-Path -LiteralPath $Archive) {
  throw "Refusing to overwrite $Archive."
}
$parent = Split-Path -Parent $Archive
if ($parent) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
Compress-Archive -Path (Join-Path $Results "*") -DestinationPath $Archive `
  -CompressionLevel Optimal
Write-Output "Upload $Archive as proof of execution."
