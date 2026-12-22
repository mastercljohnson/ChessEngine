param(
    [string]$Engine = "",
    [string]$Opponent = "",
    [int]$Games = 20,
    [string]$Time = "5+0.05",
    [int]$Skill = 0
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
if (-not $Engine) { $Engine = Join-Path $root "target\release\engine.exe" }
if (-not $Opponent) {
    $Opponent = Join-Path $root "tools\stockfish\stockfish\stockfish-windows-x86-64-universal.exe"
}
$fastchess = Join-Path $root "tools\fastchess\fastchess-windows-x86-64\fastchess.exe"
$book = Join-Path $root "tools\books\8moves_v3.pgn"
$gamesDir = Join-Path $root "games"
New-Item -ItemType Directory -Force $gamesDir | Out-Null
if (-not (Test-Path $Engine)) { & (Join-Path $PSScriptRoot "build.ps1") }

$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$pgn = Join-Path $gamesDir "match-$stamp.pgn"

& $fastchess `
    -engine cmd=$Engine name=engine `
    -engine cmd=$Opponent name=opponent option.Skill` Level=$Skill `
    -each tc=$Time `
    -rounds $Games `
    -games 2 `
    -repeat `
    -concurrency 2 `
    -openings file=$book format=pgn order=random `
    -pgnout file=$pgn `
    -recover
Write-Output "games written to $pgn"
