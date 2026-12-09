param(
    [switch]$Audit,
    [switch]$IncludeOmniMini
)
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $repoRoot
$runtime = 'H:\VizIdeas-tools\basal-3.0.3-env\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $runtime)) { throw "Missing runtime: $runtime" }
$max2 = Join-Path $env:USERPROFILE '.ollama\models\blobs\sha256-625ca6992dfd81c159dc14c5a2a571175fa6408e5d53006333379a263b6f400c'
$max3 = (Get-Content 'results\q5-two-way-max-full\metadata.json' -Raw | ConvertFrom-Json).model_path
$queue = @(
    @{ Name = 'Basal 2.0 Max'; Profile = 'max'; Layers = '39'; Free = '6900'; Model = $max2; Output = 'basal-2-max-q5-native-gpu39'; Flags = @('--causal') }
    @{ Name = 'Basal 3.0 Max'; Profile = 'max'; Layers = '39'; Free = '6900'; Model = $max3; Output = 'basal-3-max-q5-native-gpu39'; Flags = @() }
)

if ($IncludeOmniMini) {
    $omni = (Get-Content 'results\q5-two-way-omni-mini-full\metadata.json' -Raw | ConvertFrom-Json).model_path
    $queue += @{ Name = 'Basal Omni 2.0 Mini'; Profile = 'omni-mini'; Layers = '-1'; Free = '6000'; Model = $omni; Output = 'basal-omni-2-mini-q5-native-all-gpu'; Flags = @() }
}

$mutex = [System.Threading.Mutex]::new($false, 'Local\LLMSchoolbenchBasalMax39')
$ownsMutex = $false
try {
    try { $ownsMutex = $mutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $ownsMutex = $true }
    if (-not $ownsMutex) { throw 'The Basal Max queue is already running.' }

    & $runtime -B -u scripts\verify_basal_max_tokens.py
    if ($LASTEXITCODE -ne 0) { throw 'Shared prompt verification failed.' }
    for ($i = 0; $i -lt $queue.Count; $i++) {
        $job = $queue[$i]
        $suffix = if ($Audit) { '-audit' } else { '-full' }
        $out = Join-Path 'results' ($job.Output + $suffix)
        New-Item -ItemType Directory -Force -Path $out | Out-Null
        $flags = @($job.Flags)
        if ($Audit) { $flags += '--audit-sample' }
        $argsForJob = @('-B', '-u', 'scripts\q5_full_native.py', $job.Profile, $job.Model,
            '--gpu-layers', $job.Layers, '--min-free-vram', $job.Free, '--output', $out) + $flags

        Write-Output "=== $($i + 1)/$($queue.Count) $($job.Name) ==="
        $previousErrorPreference = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            & $runtime @argsForJob 2>> (Join-Path $out 'backend.log')
            $code = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $previousErrorPreference
        }
        if ($code -ne 0) { throw "$($job.Name) failed ($code). See $out\backend.log. Rerun to resume." }
    }
    Write-Output 'Basal Max queue complete.'
} finally {
    if ($ownsMutex) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
