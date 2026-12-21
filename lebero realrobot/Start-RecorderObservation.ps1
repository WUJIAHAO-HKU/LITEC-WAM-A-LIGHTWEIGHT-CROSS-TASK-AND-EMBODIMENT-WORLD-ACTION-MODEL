param([string]$RunDirectory = 'latest')
$ErrorActionPreference = 'Stop'
& 'C:\Anaconda\envs\eiwam_realrobot\python.exe' (Join-Path $PSScriptRoot 'pygame_bimanual_recorder.py') --observe-inference $RunDirectory --config (Join-Path $PSScriptRoot 'config.json')
if ($LASTEXITCODE -ne 0) { throw 'Read-only observation window stopped with an error. Inference runs independently.' }
