param(
    [switch]$Plan,
    [ValidateSet('clef-flash-q4','bespoke-nimble-9b-v3-q4')]
    [string[]]$Include = @('clef-flash-q4','bespoke-nimble-9b-v3-q4')
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $repoRoot
$python = Join-Path $repoRoot '.venv\Scripts\python.exe'
$runner = 'scripts\decision_gguf_full.py'
$jobs = @(
    @{ Id = 'clef-flash-q4'; Name = 'Cloudflare Clef-Flash 9B Q4'; Model = 'H:\HuggingFace\hub\models--ggml-org--Clef-Flash-GGUF\snapshots\c3d925454595d792d5333da8b35f3c09911f7568\Clef-Flash-Q4_K_M.gguf' }
    @{ Id = 'bespoke-nimble-9b-v3-q4'; Name = 'Bespoke Nimble 9B v3 Q4'; Model = 'H:\HuggingFace\hub\models--ggml-org--Bespoke-Nimble-9B-v3-GGUF\snapshots\679d9dee38a9f8e2dea7c0db2d638bb75e90ecf5\Bespoke-Nimble-9B-v3-Q4_K_M.gguf' }
) | Where-Object { $Include -contains $_.Id }

foreach ($path in @($python, $runner) + @($jobs | ForEach-Object { $_.Model })) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing benchmark input: $path" }
}

$estimatedHours = 0.0
foreach ($job in $jobs) {
    $pilot = "results\$($job.Id)-pilot-30-g99-b1024"
    $summary = Get-Content -Raw -LiteralPath "$pilot\summary.json" | ConvertFrom-Json
    $placement = Get-Content -Raw -LiteralPath "$pilot\placement.json" | ConvertFrom-Json
    $job.Layers = [int]$placement.actual_gpu_layers[0]
    $job.TotalLayers = [int]$placement.actual_gpu_layers[1]
    if ($summary.valid -ne 30 -or $job.Layers -ne $job.TotalLayers) {
        throw "$($job.Name) is missing a valid full-offload pilot."
    }
    $estimatedHours += $summary.estimated_full_hours
    Write-Output "$($job.Name) | $($job.Layers)/$($job.TotalLayers) GPU layers | about $([math]::Round($summary.estimated_full_hours * 60, 1)) min"
}
Write-Output "Estimated inference total: $([math]::Round($estimatedHours * 60, 1)) min"
if ($Plan) { return }

$mutex = [Threading.Mutex]::new($false, 'Local\LLMSchoolbenchGPUReplay')
$owns = $false
try {
    try { $owns = $mutex.WaitOne(0) }
    catch [Threading.AbandonedMutexException] { $owns = $true }
    if (-not $owns) { throw 'Another GPU queue is already running.' }

    foreach ($job in $jobs) {
        Write-Output "=== $($job.Name) ==="
        & $python -B -u $runner $job.Id $job.Model --save-probabilities --gpu-layers 99 --batch-size 1024 --expect-gpu-layers $job.Layers
        if ($LASTEXITCODE -ne 0) { throw "$($job.Name) stopped. See results\$($job.Id)-full\server.log. Rerun to resume." }
    }
    Write-Output 'Clef and Nimble queue complete.'
} finally {
    if ($owns) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
