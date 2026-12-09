param([switch]$Plan)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $repoRoot
$python = Join-Path $repoRoot '.venv\Scripts\python.exe'
$runner = 'scripts\decision_gguf_full.py'
$jobs = @(
    @{ Id = 'h2o-lightning-v2-q8'; Name = 'H2O Lightning 4B v2.0 Q8'; Layers = 34; Minutes = 14
        Model = 'H:\HuggingFace\hub\models--h2oai--h2o-lightning-4b-gguf\snapshots\7b02f9d44f34355cdcc7388704154f546aa5dedd\h2o-lightning-4b-Q8_0.gguf'; Flags = @('--normalize-nfc') }
    @{ Id = 'evalengine-decision-4b-q4'; Name = 'Eval Engine Decision-4B Q4'; Layers = 33; Minutes = 47
        Model = 'H:\HuggingFace\hub\models--evalengine--decision-4b-gguf\snapshots\76b147cb5da4585aed9ae026dda18a3c9d78305b\decision-4b-Q4_K_M.gguf'; Flags = @('--evalengine') }
)
foreach ($job in $jobs) {
    Write-Output "$($job.Name) | $($job.Layers)/$($job.Layers) GPU layers | about $($job.Minutes) min"
}
if ($Plan) { return }

foreach ($path in @($python, $runner) + @($jobs | ForEach-Object { $_.Model })) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing benchmark input: $path" }
}

$mutex = [Threading.Mutex]::new($false, 'Local\LLMSchoolbenchGPUReplay')
$owns = $false
try {
    try { $owns = $mutex.WaitOne(0) }
    catch [Threading.AbandonedMutexException] { $owns = $true }
    if (-not $owns) { throw 'Another GPU queue is already running.' }

    for ($i = 0; $i -lt $jobs.Count; $i++) {
        $job = $jobs[$i]
        $flags = $job.Flags
        Write-Output "=== $($i + 1)/$($jobs.Count) $($job.Name) ==="
        & $python -B -u $runner $job.Id $job.Model --save-probabilities --gpu-layers 99 --batch-size 1024 --expect-gpu-layers $job.Layers @flags
        if ($LASTEXITCODE -ne 0) { throw "$($job.Name) stopped. See results\$($job.Id)-full\server.log. Rerun to resume." }
    }
    Write-Output 'Lightning and Eval Engine queue complete.'
} finally {
    if ($owns) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
