param(
    [ValidateRange(0,3600)][double]$MaxSeconds = 2,
    [ValidateRange(1,60)][int]$Stride = 1
)
$ErrorActionPreference='Stop'
& 'C:\Anaconda\envs\eiwam_realrobot\python.exe' (Join-Path $PSScriptRoot 'scene_alignment_viewer.py') --max-seconds $MaxSeconds --stride $Stride
if ($LASTEXITCODE -ne 0) { throw 'Alignment viewer stopped. Close other camera programs and inspect the error above.' }
