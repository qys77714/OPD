#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

# ==============================================================================
# End-to-End MOPD & OPD Paper Insight Verification Suite (Qwen3-4B)
# ==============================================================================
# Usage on GPU Server:
#   bash scripts/run_mopd_suite.sh
# ==============================================================================

echo "[1/5] Preparing multi-domain dataset (Math + Code + Concise IF)..."
uv run --extra train --extra eval python scripts/build_dataset.py --mode hf --n-math 4000 --n-code 4000 --n-if 4000 --eval-per-domain 100

echo "[2/5] Running Baselines (Off-Policy SFT, Mix-RL GRPO, Task-Arithmetic Param-Merge)..."
uv run --extra train --extra eval python scripts/train.py --config configs/baselines/off_policy_sft.yaml
uv run --extra train --extra eval python scripts/train.py --config configs/baselines/mix_rl_grpo.yaml

echo "[3/5] Running Vanilla MOPD (verifies IF token-budget starvation & cross-teacher disagreement probe)..."
uv run --extra train --extra eval python scripts/train.py --config configs/mopd/mopd_naive.yaml

echo "[4/5] Running Open-MOPD Ablation Ladder (+Token-Share Balance -> +Gap-Aware -> +Reward Refresh)..."
uv run --extra train --extra eval python scripts/train.py --config configs/mopd/open_mopd_full.yaml \
  --override train.experiment_name=open_mopd_step1_tsb \
  --override train.output_dir=outputs/open_mopd_step1_tsb \
  --override algorithm.gap_aware_budget=false \
  --override algorithm.student_reward_refresh=false

uv run --extra train --extra eval python scripts/train.py --config configs/mopd/open_mopd_full.yaml \
  --override train.experiment_name=open_mopd_step2_tsb_gap \
  --override train.output_dir=outputs/open_mopd_step2_tsb_gap \
  --override algorithm.student_reward_refresh=false

uv run --extra train --extra eval python scripts/train.py --config configs/mopd/open_mopd_full.yaml

echo "[5/5] Running DN-MOPD & CA-MOPD..."
uv run --extra train --extra eval python scripts/train.py --config configs/mopd/dn_mopd.yaml
uv run --extra train --extra eval python scripts/train.py --config configs/mopd/ca_mopd.yaml

echo "[Eval] Comparing all checkpoints on NCIS & Headroom Recovery Ratio..."
uv run --extra train --extra eval python scripts/evaluate.py --checkpoints \
  OffPolicySFT=outputs/off_policy_sft/checkpoint-final \
  MixRL=outputs/mix_rl_grpo/checkpoint-final \
  VanillaMOPD=outputs/mopd_naive/checkpoint-final \
  OpenMOPD_TSB=outputs/open_mopd_step1_tsb/checkpoint-final \
  OpenMOPD_Full=outputs/open_mopd_full/checkpoint-final \
  DN_MOPD=outputs/dn_mopd/checkpoint-final \
  CA_MOPD=outputs/ca_mopd/checkpoint-final
