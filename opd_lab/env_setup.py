from __future__ import annotations

import os
import tempfile
from pathlib import Path


def configure_local_caches(repo_root: Path | None = None) -> Path:
    """
    Ensures HuggingFace, Triton JIT kernels, Torch hub, and Python `tempfile`
    default to `<repo>/downloads/.cache` instead of `/home/<user>/.cache` (which
    frequently runs out of quota on shared GPU servers).
    Must be called BEFORE importing `torch`, `transformers`, or `datasets`.
    """
    root = repo_root or Path(__file__).resolve().parents[1]
    cache_base = Path(os.environ.get("OPD_CACHE_ROOT", str(root / "downloads" / ".cache"))).resolve()

    subdirs = [
        cache_base / "tmp",
        cache_base / "huggingface" / "hub",
        cache_base / "huggingface" / "datasets",
        cache_base / "huggingface" / "xet",
        cache_base / "torch",
        cache_base / "triton",
        cache_base / "wandb",
    ]
    for d in subdirs:
        d.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("TMPDIR", str(cache_base / "tmp"))
    tempfile.tempdir = os.environ["TMPDIR"]

    os.environ.setdefault("HF_HOME", str(cache_base / "huggingface"))
    os.environ.setdefault("HF_HUB_CACHE", str(cache_base / "huggingface" / "hub"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_base / "huggingface" / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_base / "huggingface" / "datasets"))
    os.environ.setdefault("HF_XET_CACHE", str(cache_base / "huggingface" / "xet"))
    os.environ.setdefault("TORCH_HOME", str(cache_base / "torch"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(cache_base / "triton"))
    os.environ.setdefault("WANDB_CACHE_DIR", str(cache_base / "wandb"))
    return cache_base
