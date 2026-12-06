#!/usr/bin/env bash
# ==============================================================================
# Strict Zero-/home Policy:
# Redirect ALL uv, Python, XDG, pip, HuggingFace, PyTorch, Triton, Inductor,
# NLTK, vLLM, WandB, and temporary directories onto the repository's data disk
# (`<repo>/downloads/.cache` and `<repo>/.venv`). Nothing is written to $HOME!
#
# Usage:
#   source scripts/env.sh
# ==============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE_BASE="${OPD_CACHE_ROOT:-${REPO_ROOT}/downloads/.cache}"

mkdir -p \
  "${CACHE_BASE}/xdg-cache" \
  "${CACHE_BASE}/xdg-data" \
  "${CACHE_BASE}/xdg-state" \
  "${CACHE_BASE}/xdg-config" \
  "${CACHE_BASE}/uv" \
  "${CACHE_BASE}/uv-python" \
  "${CACHE_BASE}/uv-tools" \
  "${CACHE_BASE}/pip" \
  "${CACHE_BASE}/tmp" \
  "${CACHE_BASE}/huggingface/hub" \
  "${CACHE_BASE}/huggingface/datasets" \
  "${CACHE_BASE}/huggingface/xet" \
  "${CACHE_BASE}/torch" \
  "${CACHE_BASE}/torchinductor" \
  "${CACHE_BASE}/triton" \
  "${CACHE_BASE}/nltk_data" \
  "${CACHE_BASE}/vllm" \
  "${CACHE_BASE}/matplotlib" \
  "${CACHE_BASE}/wandb" \
  "${CACHE_BASE}/wandb-config"

# Generic Linux XDG base dirs (catches any library defaulting to ~/.cache or ~/.local/share)
export XDG_CACHE_HOME="${CACHE_BASE}/xdg-cache"
export XDG_DATA_HOME="${CACHE_BASE}/xdg-data"
export XDG_STATE_HOME="${CACHE_BASE}/xdg-state"

# uv & pip (keeps .venv, CPython binaries, and wheel caches strictly on data disk)
export UV_PROJECT_ENVIRONMENT="${REPO_ROOT}/.venv"
export UV_CACHE_DIR="${CACHE_BASE}/uv"
export UV_PYTHON_INSTALL_DIR="${CACHE_BASE}/uv-python"
export UV_TOOL_DIR="${CACHE_BASE}/uv-tools"
export PIP_CACHE_DIR="${CACHE_BASE}/pip"

# System temp & ML framework caches
export TMPDIR="${CACHE_BASE}/tmp"
export HF_HOME="${CACHE_BASE}/huggingface"
export HF_HUB_CACHE="${CACHE_BASE}/huggingface/hub"
export HUGGINGFACE_HUB_CACHE="${CACHE_BASE}/huggingface/hub"
export HF_DATASETS_CACHE="${CACHE_BASE}/huggingface/datasets"
export HF_XET_CACHE="${CACHE_BASE}/huggingface/xet"
export TORCH_HOME="${CACHE_BASE}/torch"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_BASE}/torchinductor"
export TRITON_CACHE_DIR="${CACHE_BASE}/triton"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export NLTK_DATA="${CACHE_BASE}/nltk_data"
export VLLM_CACHE_ROOT="${CACHE_BASE}/vllm"
export MPLCONFIGDIR="${CACHE_BASE}/matplotlib"
export WANDB_DIR="${CACHE_BASE}/wandb"
export WANDB_CACHE_DIR="${CACHE_BASE}/wandb"
export WANDB_DATA_DIR="${CACHE_BASE}/wandb"
export WANDB_CONFIG_DIR="${CACHE_BASE}/wandb-config"

echo "[OPD Env] Zero-/home mode active: all caches & runtimes -> ${CACHE_BASE}"
