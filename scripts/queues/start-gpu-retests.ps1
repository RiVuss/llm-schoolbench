param([switch]$Plan, [switch]$IncludeOmniMax)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $repoRoot

$settingsPath = 'results\ollama-gpu-retest\selected.json'
$settings = if (Test-Path -LiteralPath $settingsPath) {
    Get-Content -Raw -LiteralPath $settingsPath | ConvertFrom-Json
}
$additional = @()
if ($settings) {
    $additional = @($settings.PSObject.Properties | ForEach-Object { $_.Name } | Where-Object { $IncludeOmniMax -or $_ -ne "omni-max" })
}

Write-Output '1. Basal 2.0 Max Q5: 39/51 GPU layers'
Write-Output '2. Basal 3.0 Max Q5: 39/51 GPU layers'
Write-Output '3. Basal Omni 2.0 Mini Q5: 43/43 GPU layers'
$estimatedHours = 4.3
for ($i = 0; $i -lt $additional.Count; $i++) {
    $name = $additional[$i]
    $entry = $settings.$name
    $estimatedHours += $entry.estimated_full_hours
    Write-Output "$($i + 4). $name, GPU $($entry.actual_gpu_layers -join '/'), estimated $([math]::Round($entry.estimated_full_hours, 2)) h"
}
$flashPath = 'H:\HuggingFace\hub\models--ggml-org--vllm-d3-flash-GGUF\snapshots\1307737011b75c2d1f389243484296d9d6c54a4f\vllm-d3-flash-Q4_K_M.gguf'
$nanoPath = 'H:\HuggingFace\hub\models--vllm-sr--d3.1-nano\snapshots\2235850e24a41221d669e87578e87f845dd3388b'
$miniPath = 'H:\HuggingFace\hub\models--ggml-org--vllm-d3-mini-GGUF\snapshots\8b29fd3b87373ea85fa59cc2f26251c1591d771a\vllm-d3-mini-Q4_K_M.gguf'
$decisionJobs = @(
    @{ Name = 'd3-flash Q4_K_M'; Id = 'd3-flash-q4'; Model = $flashPath; Hours = 0.3744
        Placement = '33/33 GPU layers'; Flags = @('--gpu-layers', '99', '--batch-size', '1024', '--expect-gpu-layers', '33') }
    @{ Name = 'd3.1-nano BF16'; Id = 'd3.1-nano-bf16'; Model = $nanoPath; Hours = 1.2885
        Placement = 'all weights on CUDA'; Flags = @('--nano-runtime') }
    @{ Name = 'd3-mini Q4_K_M (3 votes)'; Id = 'd3-mini-q4-vote3'; Model = $miniPath; Hours = 0.7646
        Placement = '33/33 GPU layers'; Flags = @('--gpu-layers', '99', '--batch-size', '2048', '--expect-gpu-layers', '33', '--majority-vote') }
)
$number = 4 + $additional.Count
foreach ($job in $decisionJobs) {
    $estimatedHours += $job.Hours
    Write-Output "$number. $($job.Name), $($job.Placement), estimated $([math]::Round($job.Hours * 60)) min"
    $number++
}
Write-Output "Estimated total: $([math]::Round($estimatedHours, 2)) h"
if ($Plan) { return }

$python = Join-Path $repoRoot '.venv\Scripts\python.exe'
$required = @($python, 'H:\VizIdeas-tools\llama-b12894\llama-server.exe',
    'H:\VizIdeas-tools\basal-3.0.3-env\Scripts\python.exe', $flashPath, $miniPath,
    (Join-Path $nanoPath 'model.safetensors'), (Join-Path $nanoPath 'readout.safetensors'))
foreach ($path in $required) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing benchmark dependency: $path" }
}

$mutex = [System.Threading.Mutex]::new($false, 'Local\LLMSchoolbenchGPUReplay')
$ownsMutex = $false
try {
    try { $ownsMutex = $mutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $ownsMutex = $true }
    if (-not $ownsMutex) { throw 'The GPU retest queue is already running.' }

    & (Join-Path $PSScriptRoot 'start-basal-max-retest.ps1') -IncludeOmniMini

    if ($additional.Count -gt 0) {
        & $python -B -u scripts\ollama_gpu_retest.py --full --settings $settingsPath @additional
        if ($LASTEXITCODE -ne 0) { throw 'An Ollama run stopped. See results\ollama-gpu-retest. Rerun to resume.' }
    }
    foreach ($job in $decisionJobs) {
        Write-Output "=== $($job.Name) ==="
        $flags = $job.Flags
        & $python -B -u scripts\decision_gguf_full.py $job.Id $job.Model @flags
        if ($LASTEXITCODE -ne 0) { throw "$($job.Name) stopped. See results\$($job.Id)-full. Rerun to resume." }
    }
    Write-Output 'GPU retest queue complete.'
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
