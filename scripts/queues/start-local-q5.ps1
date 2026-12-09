param([switch]$Smoke,[switch]$Check)
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $repoRoot
$env:PYTHONUTF8='1'
$queueArgs=@('-u','scripts/local_q5_queue.py')
if($Smoke){$queueArgs+='--smoke'}
if($Check){$queueArgs+='--check'}
& 'H:\VizIdeas-tools\basal-3.0.3-env\Scripts\python.exe' @queueArgs
if($LASTEXITCODE -ne 0){throw 'Queue stopped. Saved answers retained; run the same command to resume.'}
