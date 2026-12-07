#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

# ==============================================================================
# Resume & Finish Remaining MOPD Runs at Fair 100-Step Budget!
# ------------------------------------------------------------------------------
# Reuses your ALREADY-SAVED 100-step checkpoints from Run 1 & Run 2:
#   - `outputs/exp1_vanilla_mopd/checkpoint-step-100` (already trained!)
#   - `outputs/exp2_open_mopd_tsb/checkpoint-step-100` (already trained!)
# Rebuilds dataset with fixed RLVR-IFeval constraint parsing, runs ONLY Run 3
# and Run 4 (100 steps each with KV-cache & domain-sorted early EOS speedup),
# and evaluates ALL checkpoints side-by-side at Step 100!
# ==============================================================================

CFG="configs/mopd/mopd_offtheshelf_qwen3.yaml"

echo ">>> [Step 1/4] Rebuilding processed dataset with fixed RLVR-IFeval constraint parser..."
uv run --extra train --extra eval python scripts/build_dataset.py \
  --mode hf --n-math 3000 --n-code 3000 --n-if 3000 --eval-per-domain 100

echo ">>> [Step 2/4] Running Run 3: Open-MOPD Full (100 steps, +Token-Share +Gap-Aware +Reward Refresh)..."
CUDA_VISIBLE_DEVICES=0,1 uv run --extra train --extra eval python scripts/train.py \
  --config "$CFG" \
  --override train.experiment_name=exp3_open_mopd_full \
  --override train.output_dir=outputs/exp3_open_mopd_full \
  --override train.total_steps=100

echo ">>> [Step 3/4] Running Run 4: DN-MOPD + Capability-Aware Scaling (100 steps)..."
CUDA_VISIBLE_DEVICES=0,1 uv run --extra train --extra eval python scripts/train.py \
  --config "$CFG" \
  --override algorithm.domain_advantage_norm=true \
  --override algorithm.capability_aware_scaling=true \
  --override train.experiment_name=exp4_dnca_mopd \
  --override train.output_dir=outputs/exp4_dnca_mopd \
  --override train.total_steps=100

echo ">>> [Step 4/4] Fair 100-Step Benchmark Comparison across Base, Vanilla MOPD, TSB, Open-MOPD, DN/CA-MOPD..."
CUDA_VISIBLE_DEVICES=0 uv run --extra train --extra eval python scripts/evaluate.py \
  --max-new-tokens 2560 \
  --max-per-bench 60 \
  --batch-size 8 \
  --checkpoints \
    StudentInit=Qwen/Qwen3-4B \
    VanillaMOPD_100=outputs/exp1_vanilla_mopd/checkpoint-step-100 \
    OpenMOPD_TSB_100=outputs/exp2_open_mopd_tsb/checkpoint-step-100 \
    OpenMOPD_Full_100=outputs/exp3_open_mopd_full/checkpoint-final \
    DNCA_MOPD_100=outputs/exp4_dnca_mopd/checkpoint-final
