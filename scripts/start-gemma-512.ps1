$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

Write-Host 'Gemma 4 E4B: caly zbior, budzet 512 tokenow myslenia.'
Write-Host 'Wyniki sa zapisywane po kazdym pytaniu; skrypt mozna wznowic.'
& python -u thinking_scripts/benchmark.py --model e4b --budget 512 --sample 0 --output results/gemma-e4b-think512-full
if ($LASTEXITCODE -ne 0) {
    throw "Przebieg zatrzymal sie z kodem $LASTEXITCODE. Uruchom skrypt ponownie, aby wznowic."
}
Write-Host 'Przebieg zakonczony.'
