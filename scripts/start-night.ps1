$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

# Fail before a long run if either Ollama instance is missing the required models.
$basalModels = (Invoke-RestMethod 'http://127.0.0.1:11434/api/tags').models.name
$gemmaModels = (Invoke-RestMethod 'http://127.0.0.1:11435/api/tags').models.name
foreach ($model in @('hf.co/Remek/basal-2.0-max-GGUF:Q5_K_M', 'hf.co/Remek/basal-2.0-4.5B-GGUF:Q5_K_M')) {
    if ($model -notin $basalModels) { throw "Brak modelu basal: $model" }
}
foreach ($model in @('gemma4:e4b', 'gemma4:12b')) {
    if ($model -notin $gemmaModels) { throw "Brak modelu Gemma: $model" }
}

function Invoke-Experiment {
    param([string]$Label, [string[]]$Arguments)
    Write-Host "`n=== $Label ==="
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Przebieg zakonczyl sie bledem: $($Arguments -join ' ')" }
}

# Modele pracuja kolejno. Kazdy przebieg mozna wznowic tym samym skryptem.
Invoke-Experiment -Label '1/4: basal 11B' -Arguments @('scripts/benchmark.py', '--variant', 'basal-11b', '--hide-keys', '--output', 'results/basal-11b-choice-v2')
Invoke-Experiment -Label '2/4: basal 4.5B' -Arguments @('scripts/benchmark.py', '--variant', 'basal-4.5b', '--hide-keys', '--output', 'results/basal-4.5b-choice-v2')

$env:OLLAMA_HOST = '127.0.0.1:11435'
try {
    Invoke-Experiment -Label '3/4: Gemma 4 E4B, bez myslenia' -Arguments @('gemma_scripts/benchmark.py', '--model', 'gemma4:e4b', '--thinking', 'off', '--max-tokens', '64', '--output', 'results/gemma-e4b-fast')
    & ollama stop gemma4:e4b
    Invoke-Experiment -Label '4/4: Gemma 4 12B, bez myslenia' -Arguments @('gemma_scripts/benchmark.py', '--model', 'gemma4:12b', '--thinking', 'off', '--max-tokens', '64', '--output', 'results/gemma-12b-fast')
} finally {
    & ollama stop gemma4:12b
}

Write-Host 'Przebiegi bez myslenia zakonczone. Tryby z budzetem wymagaja osobnej konfiguracji llama.cpp.'
