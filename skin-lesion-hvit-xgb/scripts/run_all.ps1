# Full pipeline for one seed on Windows PowerShell (run from the repository root).
# Usage:  .\scripts\run_all.ps1 -Seed 42 [-Config configs/default.yaml] [-External]
param(
  [int]$Seed = 42,
  [string]$Config = "configs/default.yaml",
  [switch]$External
)
$ErrorActionPreference = "Stop"
function Run($cmd) { Write-Host ">> $cmd" -ForegroundColor Cyan; Invoke-Expression $cmd; if ($LASTEXITCODE -ne 0) { throw "failed: $cmd" } }

if (-not (Test-Path "data/ham10000_index.csv")) { Run "python scripts/1_prepare_data.py --config $Config" }
Run "python scripts/2_make_split.py --config $Config --seed $Seed"
Run "python scripts/3_train_models.py --config $Config --seed $Seed --model all"
Run "python scripts/4_stack.py --config $Config --seed $Seed"
Run "python scripts/5_evaluate.py --config $Config --seed $Seed"
Run "python scripts/6_diversity.py --config $Config --seed $Seed"
Run "python scripts/7_explain.py --config $Config --seed $Seed"
if ($External) { Run "python scripts/8_external_eval.py --config $Config --seed $Seed" }
Write-Host "Done. Results in outputs/seed$Seed" -ForegroundColor Green
