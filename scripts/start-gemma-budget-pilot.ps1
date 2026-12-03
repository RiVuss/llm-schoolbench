$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

foreach ($budget in @(0, 256, 512)) {
    $output = "results/gemma-e4b-llamacpp-budget$budget-n100"
    Write-Host "`n=== Gemma E4B: budzet $budget, 100 pytan ==="
    & python -u thinking_scripts/benchmark.py --model e4b --budget $budget --sample 100 --seed 42 --output $output
    if ($LASTEXITCODE -ne 0) { throw "Przebieg dla budzetu $budget zakonczyl sie bledem ($LASTEXITCODE)." }
}
Write-Host 'Wszystkie trzy przebiegi zakonczone.'
