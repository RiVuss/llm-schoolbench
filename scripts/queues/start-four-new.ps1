param([switch]$DryRun)
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $repoRoot

# Check all prerequisites before starting a long run.
if (-not (Test-Path 'H:\VizIdeas-tools\llama-b12894\llama-server.exe')) { throw 'Brak llama-server dla Bielika-One na H:.' }
if (-not (Test-Path 'H:\OllamaModels\blobs\sha256-c3e008096b7451b4f45f51e0736cf90e9aeac449a50c4c45ed9394de17b62ac6')) { throw 'Brak modelu Bielik-One na H:.' }
if (-not (Test-Path '.\data\llmzszl-test.jsonl')) { throw 'Brak zbioru danych.' }
if (-not (Test-Path '.\.venv\Scripts\basal-serve.exe')) { throw 'Brak basal-serve w .venv.' }
foreach ($config in @('local/configs/omni-preview-config', 'local/configs/omni-max-config')) {
    if (-not (Test-Path (Join-Path $config 'basal.json'))) { throw "Brak konfiguracji: $config" }
}
try { $available = (Invoke-RestMethod 'http://127.0.0.1:11435/api/tags' -TimeoutSec 5).models.name }
catch {
    if ($DryRun) { throw 'Nie dziala Ollama z modelami na H: (port 11435); tryb kontroli nie uruchamia serwera.' }
    if (-not (Test-Path 'H:\OllamaModels')) { throw 'Nie znaleziono H:\OllamaModels.' }
    $previousHost = $env:OLLAMA_HOST
    $previousModels = $env:OLLAMA_MODELS
    try {
        $env:OLLAMA_HOST = '127.0.0.1:11435'
        $env:OLLAMA_MODELS = 'H:\OllamaModels'
        Start-Process -FilePath (Get-Command ollama.exe).Source -ArgumentList 'serve' -WindowStyle Hidden | Out-Null
    } finally {
        $env:OLLAMA_HOST = $previousHost
        $env:OLLAMA_MODELS = $previousModels
    }
    $available = $null
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        try { $available = (Invoke-RestMethod 'http://127.0.0.1:11435/api/tags' -TimeoutSec 2).models.name; break }
        catch { Start-Sleep -Seconds 1 }
    }
    if ($null -eq $available) { throw 'Nie udalo sie uruchomic Ollamy z modelami na H:.' }
}
foreach ($model in @(
    'hf.co/Remek/basal-omni-2.0-mini-preview-GGUF:Q6_K',
    'hf.co/Remek/basal-omni-1.0-max-GGUF:Q6_K',
    'hf.co/speakleash/Bielik-4.5B-v3.0-Instruct-GGUF:Q8_0',
    'hf.co/speakleash/Bielik-11B-v3.2-Instruct-GGUF:Q4_K_M'
)) {
    if ($model -notin $available) { throw "Brak modelu w Ollamie na H:: $model" }
}

$runs = @(
    @('1/5: basal-omni 2.0 mini preview', 'omni-preview'),
    @('2/5: Bielik 4.5B v3.0', 'bielik-4.5b'),
    @('3/5: basal-omni 1.0 max', 'omni-max'),
    @('4/5: Bielik 11B v3.2', 'bielik-11b')
)
foreach ($run in $runs) {
    Write-Host "`n=== $($run[0]) ==="
    if ($DryRun) {
        Write-Host "Sprawdzone: python -u scripts/four_model_benchmark.py $($run[1]) --sample 0"
        continue
    }
    & python -u scripts/four_model_benchmark.py $run[1] --sample 0
    if ($LASTEXITCODE -ne 0) { throw "Przebieg zatrzymal sie ($($run[1]), kod $LASTEXITCODE). Uruchom skrypt ponownie, aby wznowic." }
}
Write-Host "`n=== 5/5: Bielik-One 4B Q4 ==="
if ($DryRun) { Write-Host 'Sprawdzone: python -u scripts/bielik_one_run.py' }
else {
    & python -u scripts/bielik_one_run.py
    if ($LASTEXITCODE -ne 0) { throw "Bielik-One zatrzymal sie (kod $LASTEXITCODE). Uruchom skrypt ponownie, aby wznowic." }
}
if ($DryRun) { Write-Host "`nKontrola gotowa; nie uruchomiono przebiegow." }
else { Write-Host "`nWszystkie piec przebiegow zakonczone." }
