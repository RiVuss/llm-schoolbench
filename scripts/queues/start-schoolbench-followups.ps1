param([switch]$Plan, [switch]$Smoke)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $repoRoot
$python = Join-Path $repoRoot '.venv\Scripts\python.exe'
$native = 'H:\VizIdeas-tools\basal-3.0.3-env\Scripts\python.exe'
$basalBaseline = 'results\basal-3-max-q5-native-gpu39-full'
$basalMetadata = Get-Content -Raw -LiteralPath "$basalBaseline\metadata.json" | ConvertFrom-Json
$flash = 'H:\HuggingFace\hub\models--ggml-org--vllm-d3-flash-GGUF\snapshots\1307737011b75c2d1f389243484296d9d6c54a4f\vllm-d3-flash-Q4_K_M.gguf'

Write-Output '1. Basal 3.0 Max Q5, three votes (two new passes, 39/51 GPU layers): about 170 min'
Write-Output '2. d3-flash Q4, options only (33/33 GPU layers): about 19 min'
Write-Output '3. d3-flash throughput, 768 questions each at 1, 2 and 4 concurrent requests: about 3 min'
Write-Output 'Estimated total: about 3 h 15 min including setup'
if ($Plan) { return }

$required = @($python, $native, $basalMetadata.model_path, "$basalBaseline\answers.jsonl",
    'results\d3-flash-q4-vote3-full\answers.jsonl', 'results\d3-flash-q4-full\answers.jsonl', $flash)
foreach ($path in $required) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing benchmark input: $path" }
}

$mutex = [Threading.Mutex]::new($false, 'Local\LLMSchoolbenchGPUReplay')
$owns = $false
try {
    try { $owns = $mutex.WaitOne(0) }
    catch [Threading.AbandonedMutexException] { $owns = $true }
    if (-not $owns) { throw 'Another GPU queue is already running.' }

    Write-Output '=== 1/3 Basal 3.0 Max, three votes ==='
    & $native -B -u scripts\prepare_basal_vote.py
    if ($LASTEXITCODE -ne 0) { throw 'Preparation of rotated prompts stopped.' }
    $basalOutput = if ($Smoke) { 'results\basal-3-max-q5-vote3-audit' } else { 'results\basal-3-max-q5-vote3-full' }
    $flags = @()
    if ($Smoke) { $flags = @('--audit-sample') }
    New-Item -ItemType Directory -Force -Path $basalOutput | Out-Null
    try {
        $ErrorActionPreference = 'Continue'
        & $native -B -u scripts\q5_full_native.py max $basalMetadata.model_path --gpu-layers 39 --min-free-vram 6900 --output $basalOutput --vote-with $basalBaseline --vote-tokens results\q5-max-vote-tokens.json @flags 2>> "$basalOutput\backend.log"
        $basalExit = $LASTEXITCODE
    } finally { $ErrorActionPreference = 'Stop' }
    if ($basalExit -ne 0) { throw "Basal vote stopped. See $basalOutput\backend.log. Rerun to resume." }

    Write-Output '=== 2/3 d3-flash, options only ==='
    $flags = @()
    if ($Smoke) { $flags = @('--sample', '30') }
    & $python -B -u scripts\decision_gguf_full.py d3-flash-q4-options-only $flash --options-only --save-probabilities --gpu-layers 99 --batch-size 1024 --expect-gpu-layers 33 @flags
    if ($LASTEXITCODE -ne 0) { throw 'Flash options-only stopped. Rerun to resume.' }

    Write-Output '=== 3/3 d3-flash throughput ==='
    $throughputOutput = if ($Smoke) { 'results\d3-flash-throughput-smoke' } else { 'results\d3-flash-throughput' }
    $sample = if ($Smoke) { 12 } else { 768 }
    & $python -B -u scripts\flash_throughput.py $flash results\d3-flash-q4-full $throughputOutput --sample $sample
    if ($LASTEXITCODE -ne 0) { throw "Flash throughput stopped. See $throughputOutput." }

    Write-Output 'Schoolbench follow-up queue complete.'
} finally {
    if ($owns) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
