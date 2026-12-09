$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $repoRoot
$python = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw "Project Python not found: $python" }
$pythonArgs = @()
foreach ($argument in $args) {
    switch -CaseSensitive ($argument) {
        '-Smoke' { $pythonArgs += '--smoke' }
        '-Check' { $pythonArgs += '--check' }
        '-SkipQwen3' { $pythonArgs += '--skip-qwen3' }
        default { $pythonArgs += $argument }
    }
}
& $python -u scripts\small_models_queue.py @pythonArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
