param([switch]$DryRun)
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $repoRoot
$benchmarkPython = 'H:\VizIdeas-tools\basal-3.0.3-env\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:HF_HOME = 'H:\HuggingFace'
$env:HF_XET_CACHE = 'H:\HuggingFace\xet'
$env:TRITON_CACHE_DIR = 'H:\VizIdeas-tools\basal-3.0.3-cache\triton'
$env:TORCHINDUCTOR_CACHE_DIR = 'H:\VizIdeas-tools\basal-3.0.3-cache\inductor'
$env:CC = 'H:\VizIdeas-tools\basal-3.0.3-env\Lib\site-packages\triton\runtime\tcc\tcc.exe'
foreach ($required in @($benchmarkPython, 'data/llmzszl-test.jsonl', 'scripts/december_benchmark.py', 'scripts/bidirectional_reference.py', 'scripts/basal3_pilot_server.py', $env:CC)) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing prerequisite: $required" }
}
$check = @(
    'import sys',
    'from pathlib import Path',
    "sys.path.insert(0, 'scripts')",
    'from december_benchmark import PROFILES',
    'for repo, revision, _ in PROFILES.values():',
    "    root = Path('H:/HuggingFace/hub') / ('models--' + repo.replace('/', '--')) / 'snapshots' / revision",
    "    assert (root / 'config.json').is_file(), f'Missing config: {root}'",
    "    weights = list(root.glob('*.safetensors'))",
    "    assert weights and all(p.stat().st_size > 0 for p in weights), f'Missing weights: {root}'",
    "print('All pinned model snapshots are present.')"
) -join "`n"
& $benchmarkPython -c $check
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed.' }
$runs = @(
    @('basal3-mini-int8', 'about 1 hour'),
    @('omni2-nano-bf16', 'about 1.3 hours')
)
if ($DryRun) {
    foreach ($run in $runs) { Write-Host "$($run[0]): $($run[1])" }
    Write-Host 'Preflight passed. No models started.'
    return
}
$queueMutex = [System.Threading.Mutex]::new($false, 'Local\LLMSchoolbenchDecemberQueue')
$ownsMutex = $false
$failedRuns = @()
try {
    try { $ownsMutex = $queueMutex.WaitOne(0) }
    catch [System.Threading.AbandonedMutexException] { $ownsMutex = $true }
    if (-not $ownsMutex) { throw 'This queue is already running in another terminal.' }
    Write-Host 'Sequential queue; each answer is saved. Rerun this command to resume.'
    for ($i = 0; $i -lt $runs.Count; $i++) {
        $run = $runs[$i]
        Write-Host "`n=== $($i + 1)/$($runs.Count): $($run[0]) | $($run[1]) ==="
        & $benchmarkPython -u scripts/december_benchmark.py $run[0] --sample 0
        $runExitCode = $LASTEXITCODE
        if ($runExitCode -in @(130, -1073741510)) { throw 'Interrupted. Run the same command to resume.' }
        if ($runExitCode -ne 0) {
            $failedRuns += $run[0]
            Write-Warning "Run failed: $($run[0]) (exit $runExitCode). Saved answers retained; continuing with next model."
        }
    }
    if ($failedRuns.Count) { throw "Queue finished with failures: $($failedRuns -join ', '). Rerun to retry/resume." }
    Write-Host "`nAll $($runs.Count) runs completed. Results: results/night-v3-*-full/"
} finally {
    if ($ownsMutex) { $queueMutex.ReleaseMutex() }
    $queueMutex.Dispose()
}
