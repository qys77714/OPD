#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opd_lab.env_setup import configure_local_caches

configure_local_caches()

from opd_lab.data.converters import (
    convert_dapo_math_record,
    convert_ifeval_record,
    convert_kodcode_record,
    convert_livecodebench_record,
)


REQUIRED_MOPD_MODELS: List[Tuple[str, str]] = [
    ("student_hybrid", "Qwen/Qwen3-4B"),
    ("specialist_math", "Qwen/Qwen3-4B-Thinking-2507"),
    ("specialist_code", "IIGroup/X-Coder-RL-Qwen3-8B"),
    ("specialist_if", "Qwen/Qwen3-4B-Instruct-2507"),
]

OPTIONAL_MODELS: List[Tuple[str, str]] = [
    ("student_base", "Qwen/Qwen3-4B-Base"),
    ("specialist_r1_8b", "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"),
]

BENCHMARKS = ("math500", "aime2024", "livecodebench", "ifeval")
TRAIN_DATASETS = ("math_rlvr", "code_rlvr", "if_rlvr")


def _check_model_dir(model_dir: Path) -> Tuple[bool, str]:
    if not model_dir.exists():
        return False, "directory missing"

    incomplete = list(model_dir.rglob("*.incomplete")) + list(model_dir.rglob("*.part"))
    if incomplete:
        return False, f"found {len(incomplete)} unfinished .incomplete/.part file(s)"

    cfg_file = model_dir / "config.json"
    if not cfg_file.exists():
        return False, "config.json missing"

    index_file = model_dir / "model.safetensors.index.json"
    single_st = model_dir / "model.safetensors"
    shard_files: List[Path] = []

    if index_file.exists():
        with index_file.open("r", encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
        unique_shards = sorted(set(weight_map.values()))
        if not unique_shards:
            return False, "model.safetensors.index.json has empty weight_map"
        for s_name in unique_shards:
            sp = model_dir / s_name
            if not sp.exists() or sp.stat().st_size < 1024 * 1024:
                return False, f"missing or truncated weight shard: {s_name}"
            shard_files.append(sp)
    elif single_st.exists():
        if single_st.stat().st_size < 1024 * 1024:
            return False, "model.safetensors is truncated (<1MB)"
        shard_files.append(single_st)
    else:
        bins = list(model_dir.glob("pytorch_model*.bin"))
        if not bins:
            return False, "no .safetensors or pytorch_model*.bin weights found"
        shard_files.extend(bins)

    total_gb = sum(p.stat().st_size for p in shard_files) / (1024**3)
    return True, f"OK ({len(shard_files)} shard(s), {total_gb:.2f} GiB)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify downloaded models, tokenizers, benchmarks, training datasets, and CUDA GPUs."
    )
    parser.add_argument(
        "--downloads-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "downloads"),
        help="Root downloads directory (default: ./downloads).",
    )
    parser.add_argument(
        "--check-gpu",
        action="store_true",
        help="Also verify CUDA devices, VRAM, bf16 support, and run a 1-step forward pass on Qwen3-4B.",
    )
    args = parser.parse_args()

    root = Path(args.downloads_dir).expanduser().resolve()
    print(f"=== OPD-Lab Server Asset Verification (root: {root}) ===\n")

    overall_ok = True

    # 1. Verify Models & Shard Completeness
    print("[1/4] Checking Model Checkpoints & Weight Shards...")
    verified_model_dirs: Dict[str, Path] = {}
    for role, repo_id in REQUIRED_MOPD_MODELS:
        m_dir = root / "models" / repo_id.split("/")[-1]
        ok, msg = _check_model_dir(m_dir)
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {role:18s} ({repo_id}) -> {msg}")
        if ok:
            verified_model_dirs[role] = m_dir
        else:
            overall_ok = False

    for role, repo_id in OPTIONAL_MODELS:
        m_dir = root / "models" / repo_id.split("/")[-1]
        ok, msg = _check_model_dir(m_dir)
        status = "PASS" if ok else "OPT-SKIP"
        print(f"  [{status}] {role:18s} ({repo_id}) -> {msg}")

    # 2. Verify Tokenizer Vocabulary Alignment across Student & All Specialists
    print("\n[2/4] Checking Tokenizer BPE Alignment (Required for Token-Level OPD/MOPD)...")
    try:
        from transformers import AutoConfig, AutoTokenizer

        probe_text = "Solve x^2 - 5x + 6 = 0 -> \\boxed{2, 3}\n```python\ndef add(a, b): return a + b\n```"
        ref_ids = None
        ref_role = None
        for role, m_dir in verified_model_dirs.items():
            cfg = AutoConfig.from_pretrained(str(m_dir), trust_remote_code=True)
            tok = AutoTokenizer.from_pretrained(str(m_dir), trust_remote_code=True)
            ids = tok.encode(probe_text, add_special_tokens=False)
            v_sz = getattr(cfg, "vocab_size", len(tok))
            if ref_ids is None:
                ref_ids = ids
                ref_role = role
                print(f"  [PASS] {role:18s}: vocab_size={v_sz}, len(tok)={len(tok)} (reference)")
            elif ids == ref_ids:
                print(f"  [PASS] {role:18s}: vocab_size={v_sz}, 100% exact BPE token ID match with {ref_role}")
            else:
                overall_ok = False
                print(f"  [FAIL] {role:18s}: token IDs MISMATCH against {ref_role}!")
    except ImportError:
        print("  [WARN] `transformers` not installed in current Python env; run via `uv run --extra train --extra eval`.")
        overall_ok = False

    # 3. Verify Evaluation Benchmarks
    print("\n[3/4] Checking Evaluation Benchmarks (`downloads/benchmarks/*`)...")
    try:
        from datasets import load_from_disk

        for b_name in BENCHMARKS:
            b_dir = root / "benchmarks" / b_name
            if not b_dir.exists():
                overall_ok = False
                print(f"  [FAIL] {b_name:15s} -> directory missing ({b_dir})")
                continue
            ds = load_from_disk(str(b_dir))
            split_name = "test" if "test" in ds else next(iter(ds.keys()))
            split = ds[split_name]
            n_rows = len(split)
            first_row = dict(split[0])
            if b_name in ("math500", "aime2024"):
                sample_ex = convert_dapo_math_record(first_row, 0)
            elif b_name == "livecodebench":
                sample_ex = convert_livecodebench_record(first_row, 0)
            else:
                sample_ex = convert_ifeval_record(first_row, 0)

            if sample_ex is not None and sample_ex.prompt:
                print(f"  [PASS] {b_name:15s} -> split='{split_name}', rows={n_rows}, converter=OK")
            else:
                overall_ok = False
                print(f"  [FAIL] {b_name:15s} -> loaded {n_rows} rows, but converter returned None on row 0")
    except ImportError:
        print("  [WARN] `datasets` not installed in current Python env; run via `uv run --extra train --extra eval`.")
        overall_ok = False

    # 4. Verify Training Datasets
    print("\n[4/4] Checking Training Datasets (`downloads/datasets/*`)...")
    missing_train = []
    try:
        from datasets import load_from_disk

        for d_name in TRAIN_DATASETS:
            d_dir = root / "datasets" / d_name
            if not d_dir.exists():
                missing_train.append(d_name)
                print(f"  [WARN] {d_name:15s} -> not downloaded yet ({d_dir})")
                continue
            ds = load_from_disk(str(d_dir))
            split_name = "train" if "train" in ds else next(iter(ds.keys()))
            split = ds[split_name]
            row0 = dict(split[0])
            if d_name == "math_rlvr":
                ex = convert_dapo_math_record(row0, 0)
            elif d_name == "code_rlvr":
                ex = convert_kodcode_record(row0, 0)
            else:
                ex = convert_ifeval_record(row0, 0)
            status = "PASS" if (ex is not None and ex.prompt) else "WARN"
            print(f"  [{status}] {d_name:15s} -> split='{split_name}', rows={len(split)}, converter={status}")
    except ImportError:
        pass

    if missing_train:
        print(
            "\n  [Action Needed] Training datasets missing: "
            f"{missing_train}. Download them via:\n"
            "    uv run --extra train --extra eval python scripts/download_assets.py --subset datasets --hf-mirror"
        )

    # Optional Step 5: CUDA & Forward-Pass Check
    if args.check_gpu:
        print("\n[GPU Check] Inspecting CUDA GPUs & Running Forward Sanity Test...")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            print("  [FAIL] torch.cuda.is_available() is False!")
            sys.exit(1)

        n_gpus = torch.cuda.device_count()
        print(f"  [PASS] Detected {n_gpus} CUDA GPU(s) | bf16_supported={torch.cuda.is_bf16_supported()}")
        for idx in range(n_gpus):
            free_b, total_b = torch.cuda.mem_get_info(idx)
            name = torch.cuda.get_device_name(idx)
            print(f"         cuda:{idx} -> {name} ({free_b / 1024**3:.1f} / {total_b / 1024**3:.1f} GiB free)")

        if "student_hybrid" in verified_model_dirs:
            s_dir = verified_model_dirs["student_hybrid"]
            print(f"  [...] Loading {s_dir.name} onto cuda:0 in bfloat16 for 1-step forward test...")
            tok = AutoTokenizer.from_pretrained(str(s_dir), trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(str(s_dir), torch_dtype=torch.bfloat16).to("cuda:0")
            model.eval()
            inp = tok("Compute 6 * 7.", return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                out = model(**inp)
            peak_gb = torch.cuda.max_memory_allocated(0) / 1024**3
            print(f"  [PASS] Forward pass succeeded! logits={tuple(out.logits.shape)}, peak_alloc={peak_gb:.2f} GiB")

    print("\n" + ("=== VERIFICATION PASSED ===" if overall_ok else "=== VERIFICATION FOUND ISSUES ABOVE ==="))
    sys.exit(0 if overall_ok else 1)


if __name__ == "__main__":
    main()
