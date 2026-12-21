param(
    [ValidateSet(1,2,4,8)][int]$ExecSteps = 1,
    [ValidateRange(1,180)][int]$Seconds = 180,
    [switch]$HomeFirst,
    [switch]$Execute
)
$ErrorActionPreference = 'Stop'
$robotPython = 'C:\Anaconda\envs\eiwam_realrobot\python.exe'
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Execute) {
        & $robotPython 'robot_motion_interlock.py' --check
        if ($LASTEXITCODE -ne 0) { throw 'Motion interlock is active. No homing or inference was started.' }
    }
    $runStamp = Get-Date -Format 'yyyyMMdd_HHmmss_fffffff'
    if ($HomeFirst) {
        if (-not $Execute) { throw 'HomeFirst requires Execute. No robot motion was started.' }
        & $robotPython 'tape_pygame_home.py' --execute --output "probe_output/user_home_$runStamp"
        if ($LASTEXITCODE -ne 0) { throw 'Homing failed. Model execution cancelled.' }
    }
    $runArgs = @(
        'tape_closed_loop_trial.py',
        '--checkpoint','probe_output/e2e_tape_20260921/bounded_action_head_NOT_DEPLOYABLE.pt',
        '--candidate-parent','training/local_runtime/temporal_multiview_shadow_bundle_v1.pt',
        '--candidate-base','training/local_runtime/tape_full_precision_step1000.pt',
        '--camera-binding','probe_output/current_camera_identity_20260921_b/verified_binding.json',
        '--control-mode','teleop-direct',
        '--execution-profile','probe_output/teleop_direct_execution_profile_20260921.json',
        '--exec-steps',"$ExecSteps",'--seconds',"$Seconds",
        '--output',"probe_output/user_inference_${runStamp}_k$ExecSteps"
    )
    if ($ExecSteps -gt 1) {
        Write-Host 'Body cache requires fresh agreement; grippers use the latest prediction and contact guard. ExecSteps is a maximum; motor guards remain unchanged.'
    }
    if ($Execute) { $runArgs += '--execute' }
    else { $runArgs += @('--dry-cycles',"$($ExecSteps * 2)") }
    & $robotPython @runArgs
    if ($LASTEXITCODE -ne 0) { throw 'Inference stopped with an error. Inspect the output summary; do not bypass the stop.' }
} finally { Pop-Location }
