# Full local train (plots + holdout CSV). Run in PowerShell from this folder:
#   .\train_local.ps1
# GPU:  .\train_local.ps1 -Device cuda
# Override steps: .\train_local.ps1 -AdviSteps 5000

param(
    [int]$AdviSteps = 8000,
    [int]$HoldoutLastYears = 4,
    [ValidateSet("cpu", "cuda")]
    [string]$Device = "cpu"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

Write-Host "=== 1/2 Full pipeline (BNN + BNN-Kalman), ADVI steps=$AdviSteps, device=$Device ==="
python run.py --mode both --advi-steps $AdviSteps --no-progress --device $Device

Write-Host "`n=== 2/2 Holdout metrics ==="
python holdout_eval.py --holdout-last-years $HoldoutLastYears --advi-steps $AdviSteps --no-progress --device $Device

Write-Host "`nDone. See .\results\" 
