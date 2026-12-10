#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

# ==============================================================================
# Fast Single-Teacher OPD Trial on 2x RTX 4090 (Non-Thinking Short-Chain)
# ------------------------------------------------------------------------------
# Student: Qwen/Qwen3-4B (--no-thinking, LoRA r=64 on cuda:0)
# Teacher: Qwen/Qwen3-4B-Instruct-2507 (lossless bf16 on cuda:1)
#
# Modes:
#   bash scripts/run_single_opd_trial.sh trial    # Single Reverse-KL OPD (100 steps, ~35 mins) + Eval
#   bash scripts/run_single_opd_trial.sh compare  # Also runs gamma=0.95, Logit-JSD, and TIP-25% ablations
# ==============================================================================

MODE="${1:-trial}"
CFG="configs/single_opd/opd_2x4090_qwen3_nonthink.yaml"

echo ">>> [1/3] Training Single-Teacher Advantage-OPD (Reverse-KL, gamma=0, 100 steps)..."
CUDA_VISIBLE_DEVICES=0,1 uv run --extra train --extra eval python scripts/train.py \
  --config "$CFG"

if [[ "$MODE" == "compare" ]]; then
  echo ">>> [Ablation A] Advantage-OPD with gamma=0.95 (verifying Thinking Machines gamma=0 insight)..."
  CUDA_VISIBLE_DEVICES=0,1 uv run --extra train --extra eval python scripts/train.py \
    --config "$CFG" \
    --override algorithm.discount_gamma=0.95 \
    --override train.experiment_name=single_opd_gamma095 \
    --override train.output_dir=outputs/single_opd_gamma095

  echo ">>> [Ablation B] Direct Logit-OPD with GKD-JSD (Top-64 + Tail)..."
  CUDA_VISIBLE_DEVICES=0,1 uv run --extra train --extra eval python scripts/train.py \
    --config "$CFG" \
    --override algorithm.name=opd_logit_kl \
    --override algorithm.divergence_mode=jsd \
    --override algorithm.topk_logits=64 \
    --override train.experiment_name=single_opd_logit_jsd \
    --override train.output_dir=outputs/single_opd_logit_jsd

  echo ">>> [Ablation C] TIP (Token-Importance-Aware OPD, top 25% tokens only)..."
  CUDA_VISIBLE_DEVICES=0,1 uv run --extra train --extra eval python scripts/train.py \
    --config "$CFG" \
    --override algorithm.tip_keep_ratio=0.25 \
    --override train.experiment_name=single_opd_tip25 \
    --override train.output_dir=outputs/single_opd_tip25

  echo ">>> [Eval] Comparing StudentInit vs Teacher vs All 4 Single-OPD Variants (--no-thinking)..."
  CUDA_VISIBLE_DEVICES=0 uv run --extra train --extra eval python scripts/evaluate.py \
    --no-thinking \
    --max-new-tokens 1536 \
    --max-per-bench 60 \
    --batch-size 12 \
    --output-json outputs/single_opd_ablation_eval.json \
    --checkpoints \
      StudentInit=Qwen/Qwen3-4B \
      OPD_RevKL_g0=outputs/single_opd_reverse_kl_nonthink/checkpoint-final \
      OPD_RevKL_g095=outputs/single_opd_gamma095/checkpoint-final \
      OPD_Logit_JSD=outputs/single_opd_logit_jsd/checkpoint-final \
      OPD_TIP_25pct=outputs/single_opd_tip25/checkpoint-final \
      Teacher_Instruct2507=Qwen/Qwen3-4B-Instruct-2507
  exit 0
fi

echo ">>> [2/3] Evaluating StudentInit vs Single-OPD vs Teacher (--no-thinking, max_new_tokens=1536)..."
CUDA_VISIBLE_DEVICES=0 uv run --extra train --extra eval python scripts/evaluate.py \
  --no-thinking \
  --max-new-tokens 1536 \
  --max-per-bench 60 \
  --batch-size 12 \
  --output-json outputs/single_opd_trial_eval.json \
  --checkpoints \
    StudentInit=Qwen/Qwen3-4B \
    OPD_RevKL_100=outputs/single_opd_reverse_kl_nonthink/checkpoint-final \
    Teacher_Instruct2507=Qwen/Qwen3-4B-Instruct-2507

echo ">>> [3/3] Trial Complete! Results saved to outputs/single_opd_trial_eval.json"
