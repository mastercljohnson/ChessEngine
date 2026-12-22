$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$engine = Join-Path $root "target\release\engine.exe"
if (-not (Test-Path $engine)) {
    & (Join-Path $PSScriptRoot "build.ps1")
}
& $engine --gui @args
