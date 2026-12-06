from __future__ import annotations

import os
import tempfile
from pathlib import Path


def configure_local_caches(repo_root: Path | None = None) -> Path:
    """
    Strict Zero-$HOME Policy:
    Redirects XDG, HuggingFace, Triton JIT kernels, Torch/Inductor, NLTK, vLLM,
    Matplotlib, WandB, and Python `tempfile` to `<repo>/downloads/.cache` so
    nothing is ever written into `/home/<user>`.
    Must be called BEFORE importing `torch`, `transformers`, or `datasets`.
    """
    root = repo_root or Path(__file__).resolve().parents[1]
    cache_base = Path(os.environ.get("OPD_CACHE_ROOT", str(root / "downloads" / ".cache"))).resolve()

    subdirs = [
        cache_base / "xdg-cache",
        cache_base / "xdg-data",
        cache_base / "xdg-state",
        cache_base / "tmp",
        cache_base / "huggingface" / "hub",
        cache_base / "huggingface" / "datasets",
        cache_base / "huggingface" / "xet",
        cache_base / "torch",
        cache_base / "torchinductor",
        cache_base / "triton",
        cache_base / "nltk_data",
        cache_base / "vllm",
        cache_base / "matplotlib",
        cache_base / "wandb",
        cache_base / "wandb-config",
    ]
    for d in subdirs:
        d.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("XDG_CACHE_HOME", str(cache_base / "xdg-cache"))
    os.environ.setdefault("XDG_DATA_HOME", str(cache_base / "xdg-data"))
    os.environ.setdefault("XDG_STATE_HOME", str(cache_base / "xdg-state"))

    os.environ.setdefault("TMPDIR", str(cache_base / "tmp"))
    tempfile.tempdir = os.environ["TMPDIR"]

    os.environ.setdefault("HF_HOME", str(cache_base / "huggingface"))
    os.environ.setdefault("HF_HUB_CACHE", str(cache_base / "huggingface" / "hub"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_base / "huggingface" / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_base / "huggingface" / "datasets"))
    os.environ.setdefault("HF_XET_CACHE", str(cache_base / "huggingface" / "xet"))
    os.environ.setdefault("TORCH_HOME", str(cache_base / "torch"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_base / "torchinductor"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(cache_base / "triton"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("NLTK_DATA", str(cache_base / "nltk_data"))
    os.environ.setdefault("VLLM_CACHE_ROOT", str(cache_base / "vllm"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache_base / "matplotlib"))
    os.environ.setdefault("WANDB_DIR", str(cache_base / "wandb"))
    os.environ.setdefault("WANDB_CACHE_DIR", str(cache_base / "wandb"))
    os.environ.setdefault("WANDB_DATA_DIR", str(cache_base / "wandb"))
    os.environ.setdefault("WANDB_CONFIG_DIR", str(cache_base / "wandb-config"))
    return cache_base
