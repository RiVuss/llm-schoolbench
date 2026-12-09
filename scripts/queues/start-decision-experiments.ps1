param([switch]$Plan, [switch]$Smoke)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $repoRoot

$python = Join-Path $repoRoot '.venv\Scripts\python.exe'
$runner = 'scripts\decision_gguf_full.py'
$cascade = 'scripts\flash_basal_cascade.py'
$basalResults = 'results\basal-3-max-q5-native-gpu39-full'
$jobs = @(
    @{ Name = 'd3-flash Q4, three votes'; Id = 'd3-flash-q4-vote3'; Minutes = 62.5; Layers = 33; Batch = 1024
        Model = 'H:\HuggingFace\hub\models--ggml-org--vllm-d3-flash-GGUF\snapshots\1307737011b75c2d1f389243484296d9d6c54a4f\vllm-d3-flash-Q4_K_M.gguf'; Flags = @('--majority-vote') }
    @{ Name = 'Perplexity Decider Flash 1.3 Q4'; Id = 'pplx-decider-flash-v13-q4'; Minutes = 14.1; Layers = 33; Batch = 2048
        Model = 'H:\HuggingFace\hub\models--fxoz--pplx-decider-flash-v1.3-GGUF\snapshots\6ff75cda62a1cbbceda5d0a24b81dab874a28b85\pplx-decider-flash-v1.3-Q4_K_M.gguf'; Flags = @() }
    @{ Name = 'Liquid d1-2B Q4'; Id = 'liquid-d1-2b-q4'; Minutes = 5.5; Layers = 25; Batch = 2048
        Model = 'H:\HuggingFace\hub\models--LiquidAI--d1-2B-GGUF\snapshots\4a181094d1b6addfaa3a0956f78e7ab2aa406a0c\d1-2B-Q4_K_M.gguf'; Flags = @() }
)
$total = ($jobs | ForEach-Object { $_.Minutes } | Measure-Object -Sum).Sum
foreach ($job in $jobs) {
    Write-Output "$($job.Name) | $($job.Layers)/$($job.Layers) GPU layers | about $($job.Minutes) min"
}
Write-Output 'Flash-to-Basal replay after Flash: first-pass probability margin, 10% and 25% fallback'
Write-Output "Estimated inference total: $([math]::Round($total)) min"
if ($Plan) { return }

$required = @($python, $runner, $cascade, (Join-Path $basalResults 'metadata.json'),
    (Join-Path $basalResults 'answers.jsonl')) + @($jobs | ForEach-Object { $_.Model })
foreach ($path in $required) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing benchmark input: $path" }
}

$mutex = [Threading.Mutex]::new($false, 'Local\LLMSchoolbenchGPUReplay')
$owns = $false
try {
    try { $owns = $mutex.WaitOne(0) }
    catch [Threading.AbandonedMutexException] { $owns = $true }
    if (-not $owns) { throw 'Another GPU queue is already running.' }

    $sample = 12
    $sampleFlags = @()
    if ($Smoke) {
        Write-Output "Smoke mode: $sample shared questions per model."
        $sampleFlags = @('--sample', "$sample")
    }
    for ($i = 0; $i -lt $jobs.Count; $i++) {
        $job = $jobs[$i]
        $flags = @($job.Flags) + $sampleFlags
        $suffix = if ($Smoke) { "-pilot-$sample-g99-b$($job.Batch)" } else { '-full' }
        $outdir = "results\$($job.Id)$suffix"
        Write-Output "=== $($i + 1)/$($jobs.Count) $($job.Name) ==="
        & $python -B -u $runner $job.Id $job.Model --save-probabilities --gpu-layers 99 --batch-size $job.Batch --expect-gpu-layers $job.Layers @flags
        if ($LASTEXITCODE -ne 0) { throw "$($job.Name) stopped. See $outdir\server.log. Rerun to resume." }

        if ($job.Id -eq 'd3-flash-q4-vote3') {
            Write-Output '=== Flash-to-Basal replay ==='
            $cascadeOutput = if ($Smoke) { 'results\flash-basal-cascade-smoke' } else { 'results\flash-basal-cascade-full' }
            $replayFlags = @()
            if ($Smoke) { $replayFlags = @('--pilot') }
            & $python -B -u $cascade --flash $outdir --basal $basalResults --output $cascadeOutput @replayFlags
            if ($LASTEXITCODE -ne 0) { throw 'Flash-to-Basal replay failed.' }
        }
    }
    Write-Output 'Decision experiments complete.'
} finally {
    if ($owns) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
