#!/usr/bin/env bash
# ==============================================================================
# Redirect all uv, Python, HuggingFace, PyTorch, Triton, and temp caches onto
# the repository's data disk (`<repo>/downloads/.cache`) when `/home` is full.
# Usage:
#   source scripts/env.sh
# ==============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE_BASE="${OPD_CACHE_ROOT:-${REPO_ROOT}/downloads/.cache}"

mkdir -p \
  "${CACHE_BASE}/uv" \
  "${CACHE_BASE}/uv-python" \
  "${CACHE_BASE}/tmp" \
  "${CACHE_BASE}/huggingface/hub" \
  "${CACHE_BASE}/huggingface/datasets" \
  "${CACHE_BASE}/huggingface/xet" \
  "${CACHE_BASE}/torch" \
  "${CACHE_BASE}/triton" \
  "${CACHE_BASE}/wandb"

export UV_CACHE_DIR="${CACHE_BASE}/uv"
export UV_PYTHON_INSTALL_DIR="${CACHE_BASE}/uv-python"
export TMPDIR="${CACHE_BASE}/tmp"
export HF_HOME="${CACHE_BASE}/huggingface"
export HF_HUB_CACHE="${CACHE_BASE}/huggingface/hub"
export HUGGINGFACE_HUB_CACHE="${CACHE_BASE}/huggingface/hub"
export HF_DATASETS_CACHE="${CACHE_BASE}/huggingface/datasets"
export HF_XET_CACHE="${CACHE_BASE}/huggingface/xet"
export TORCH_HOME="${CACHE_BASE}/torch"
export TRITON_CACHE_DIR="${CACHE_BASE}/triton"
export WANDB_CACHE_DIR="${CACHE_BASE}/wandb"

echo "[OPD Env] All caches (uv / HF / Triton / Torch / TMPDIR) -> ${CACHE_BASE}"
