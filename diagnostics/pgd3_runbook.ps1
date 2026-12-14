# PGD-3 runbook: confirmatory evaluation of the C4 escape capability, then pretrained multi-step Hybrid PPO vs a matched pretrained PPO control.
# Run from the repository root in PowerShell:   .\diagnostics\pgd3_runbook.ps1 -Step <name>
# Steps are independent and idempotent where possible; run them in order. Nothing here commits or pushes.
#
#   confirm    confirmatory PPO-relative screen on two FRESH pools (seeds 9931, 9932: reserved in configs/pgd2_*.toml, never used), same rule as the
#              re-screen; PASS needs USEFUL at k20 on BOTH pools
#   prepare    snapshot the C4 capability (pred_001) into a manifest, and widen the pretrained policy to 5+1 actions (diagnostics/hybrid_warmstart.py)
#   smoke      20k-step runs of both arms (checks the command lines; about 5 to 10 minutes)
#   train      the matched pair, 3 seeds each (see the arm table below)
#   evaluate   multi-level gameplay evaluation of all six runs (hybrid runs also with the capability removed)
#
# Arms (identical except the action space):
#   pgd3_ppo_ctl_s{1,2,3}   pretrained PPO control: init = runs/bcft_d1h64_combined_s1/model.zip, Discrete(5)
#   pgd3_hyb_c4_s{1,2,3}    pretrained Hybrid PPO: init = the same weights widened to Discrete(6) (primitive behaviour preserved, capability start prob ~2%),
#                           capability pred_001 (C4) executed as an option of at most 20 steps (hybrid.max_option_steps = 20)
# Shared: reward safe_speedrun (the existing survival-plus-progress preset: speedrun + life_loss -250), stationary mask, 200k primitive steps,
#         checkpoints and evaluations every 50k, the bcft run's PPO hyperparameters (lr 1e-4, n_steps 256, batch 512, 4 epochs, ent 0.01).
param([Parameter(Mandatory = $true)][ValidateSet("confirm", "prepare", "smoke", "train", "evaluate")] [string]$Step)
$ErrorActionPreference = "Stop"
$Py = ".\.venv\Scripts\python"
$Lib = "runs/pgd3/disc_predictive_c4_safe_looping"
$Init = "runs/bcft_d1h64_combined_s1/model.zip"
$Warm = "runs/pgd3/warmstart_bcft200k_c4"
$Steps = 200000
$Common = @("--mask", "stationary", "--objective", "safe_speedrun", "--timesteps", "$Steps",
            "--set", "train.checkpoint_freq=50000", "--set", "eval.freq=50000",
            "--set", "ppo.learning_rate=0.0001", "--set", "ppo.n_steps=256", "--set", "ppo.batch_size=512", "--set", "ppo.n_epochs=4", "--set", "ppo.ent_coef=0.01")

function Manifest { (Get-ChildItem "$Lib/manifests" -Filter "*.json" | Sort-Object LastWriteTime | Select-Object -Last 1).FullName }

switch ($Step) {
  "confirm" {
    # the capability alone, executed as an option (k5, k20) with its matched directional hold; same harness and decision rule as runs/pgd3/screen_9925_c4_200
    foreach ($s in 9931, 9932) {
      & $Py -W ignore -m diagnostics.capability_screen run runs/pgd3/arms_c4conf.json --seed $s --policies speedrun_ppo,bcft_200k --states-per-policy 420 `
          --per-stratum 100 --per-later 0 --per-other 0 --out "runs/pgd3/confirm_${s}_c4"
      & $Py -W ignore -m diagnostics.capability_screen analyze "runs/pgd3/confirm_${s}_c4" | Select-String "escape k20"
    }
    Write-Host "PASS only if both 'escape k20' lines end in USEFUL."
  }
  "prepare" {
    & $Py -m skillforge.discovery library snapshot --config configs/discovery_predictive_strategic.toml --library $Lib --ids pred_001
    $m = Manifest; Write-Host "manifest: $m"
    & $Py -W ignore -m diagnostics.hybrid_warmstart runs/bcft_d1h64_combined_s1 $Warm --capabilities 1 --init-prob 0.02
    Get-Content "$Warm/warmstart.json"
  }
  "smoke" {
    $m = Manifest
    & $Py -W ignore -m skillforge.train --name pgd3_smoke_ppo @Common --timesteps 20000 --seed 1 --set "train.init_model=$Init"
    & $Py -W ignore -m skillforge.train --name pgd3_smoke_hyb @Common --timesteps 20000 --seed 1 --set "train.init_model=$Warm/model.zip" `
        --set "hybrid.manifest=$m" --set "hybrid.library=$Lib" --set "hybrid.allow_non_production=true" --set "hybrid.max_option_steps=20"
  }
  "train" {
    $m = Manifest
    foreach ($s in 1, 2, 3) {
      & $Py -W ignore -m skillforge.train --name "pgd3_ppo_ctl_s$s" @Common --seed $s --set "train.init_model=$Init"
      & $Py -W ignore -m skillforge.train --name "pgd3_hyb_c4_s$s" @Common --seed $s --set "train.init_model=$Warm/model.zip" `
          --set "hybrid.manifest=$m" --set "hybrid.library=$Lib" --set "hybrid.allow_non_production=true" --set "hybrid.max_option_steps=20"
    }
  }
  "evaluate" {
    $runs = foreach ($s in 1, 2, 3) { "runs/pgd3_ppo_ctl_s$s"; "runs/pgd3_hyb_c4_s$s" }
    & $Py -W ignore -m diagnostics.gameplay_eval @runs --curriculum --out runs/gameplay_eval/pgd3_hybrid_vs_ppo.json
  }
}
