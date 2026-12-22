$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$engine = Join-Path $root "target\release\engine.exe"
if (-not (Test-Path $engine)) {
    & (Join-Path $PSScriptRoot "build.ps1")
}
$gui = Join-Path $root "tools\cutechess\cutechess-1.5.1-win64\cutechess.exe"
Start-Process $gui
Write-Output "Cute Chess opened. Add an engine with command:"
Write-Output $engine
Write-Output "Protocol: UCI"
