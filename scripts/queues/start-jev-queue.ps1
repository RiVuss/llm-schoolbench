$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $repoRoot

$python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
$queue = @(
    @{ Name = 'OneJev 4B Q4_K_M'; Script = 'scripts\onejev_benchmark.py' }
    @{ Name = 'JevK5 4B v0.3 Q5_K_M'; Script = 'scripts\jevk5_benchmark.py' }
)
for ($i = 0; $i -lt $queue.Count; $i++) {
    $job = $queue[$i]
    Write-Output "=== $($i + 1)/$($queue.Count) $($job.Name) ==="
    & $python -B -u $job.Script --full
    if ($LASTEXITCODE -ne 0) {
        throw "$($job.Name) failed with exit code $LASTEXITCODE. Rerun this script to resume."
    }
}
Write-Output 'Decision model queue complete.'
