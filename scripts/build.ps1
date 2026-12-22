$ErrorActionPreference = "Stop"
$env:Path = "$env:USERPROFILE\.cargo\bin;" + $env:Path
Set-Location (Split-Path $PSScriptRoot -Parent)
cargo build --release
Write-Output "built target\release\engine.exe"
