#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

# ==============================================================================
# 2x RTX 4090 (24GB) Off-the-Shelf Specialist MOPD Ablation & Insight Runner
# ==============================================================================
# Modes:
#   bash scripts/run_2x4090_offtheshelf_ablation.sh smoke   # 5-step GPU/VRAM sanity check (~5 mins)
#   bash scripts/run_2x4090_offtheshelf_ablation.sh full    # Full MOPD vs Open-MOPD vs DN/CA-MOPD suite
# ==============================================================================

MODE="${1:-smoke}"
CFG="configs/mopd/mopd_offtheshelf_qwen3.yaml"

if [[ "$MODE" == "smoke" ]]; then
  echo ">>> [Smoke Check] Running 5 steps on 2x 4090 to verify VRAM (<20GB/card), routing & probes..."
  CUDA_VISIBLE_DEVICES=0,1 uv run --extra train --extra eval python scripts/train.py \
    --config "$CFG" \
    --override train.experiment_name=smoke_check_2x4090 \
    --override train.output_dir=outputs/smoke_check_2x4090 \
    --override train.total_steps=5 \
    --override train.log_every=1 \
    --override train.eval_every=5 \
    --override train.probe_disagreement_every=2 \
    --override data.rollout_prompts_per_step=6 \
    --override data.max_new_tokens=512 \
    --override data.max_eval_samples=9
  echo ">>> [Smoke Check Passed] Ready for full experiments!"
  exit 0
fi

echo ">>> [Run 1/4] Vanilla MOPD (1:1:1 prompts, no token-share balance -> exposes IF starvation)..."
CUDA_VISIBLE_DEVICES=0,1 uv run --extra train --extra eval python scripts/train.py \
  --config "$CFG" \
  --override algorithm.name=mopd_naive \
  --override algorithm.token_share_balancing=false \
  --override algorithm.gap_aware_budget=false \
  --override algorithm.student_reward_refresh=false \
  --override train.experiment_name=exp1_vanilla_mopd \
  --override train.output_dir=outputs/exp1_vanilla_mopd

echo ">>> [Run 2/4] Open-MOPD Step 1 (+Token-Share Balancing only)..."
CUDA_VISIBLE_DEVICES=0,1 uv run --extra train --extra eval python scripts/train.py \
  --config "$CFG" \
  --override algorithm.gap_aware_budget=false \
  --override algorithm.student_reward_refresh=false \
  --override train.experiment_name=exp2_open_mopd_tsb \
  --override train.output_dir=outputs/exp2_open_mopd_tsb

echo ">>> [Run 3/4] Open-MOPD Full (+Token-Share + Gap-Aware Budget + Student Reward Refresh)..."
CUDA_VISIBLE_DEVICES=0,1 uv run --extra train --extra eval python scripts/train.py \
  --config "$CFG" \
  --override train.experiment_name=exp3_open_mopd_full \
  --override train.output_dir=outputs/exp3_open_mopd_full

echo ">>> [Run 4/4] DN-MOPD + Capability-Aware Scaling..."
CUDA_VISIBLE_DEVICES=0,1 uv run --extra train --extra eval python scripts/train.py \
  --config "$CFG" \
  --override algorithm.domain_advantage_norm=true \
  --override algorithm.capability_aware_scaling=true \
  --override train.experiment_name=exp4_dnca_mopd \
  --override train.output_dir=outputs/exp4_dnca_mopd

echo ">>> [Evaluation] Benchmarking Base vs Vanilla MOPD vs Open-MOPD vs DN/CA-MOPD..."
CUDA_VISIBLE_DEVICES=0 uv run --extra train --extra eval python scripts/evaluate.py \
  --max-new-tokens 3072 \
  --max-per-bench 100 \
  --batch-size 12 \
  --checkpoints \
    StudentInit=Qwen/Qwen3-4B \
    VanillaMOPD=outputs/exp1_vanilla_mopd/checkpoint-final \
    OpenMOPD_TSB=outputs/exp2_open_mopd_tsb/checkpoint-final \
    OpenMOPD_Full=outputs/exp3_open_mopd_full/checkpoint-final \
    DNCA_MOPD=outputs/exp4_dnca_mopd/checkpoint-final
