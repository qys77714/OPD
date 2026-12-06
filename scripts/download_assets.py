#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opd_lab.env_setup import configure_local_caches

configure_local_caches()


RECOMMENDED_MODELS: Dict[str, str] = {
    "student_base": "Qwen/Qwen3-4B-Base",
    "student_hybrid": "Qwen/Qwen3-4B",
    "specialist_if": "Qwen/Qwen3-4B-Instruct-2507",
    "specialist_math_reasoning": "Qwen/Qwen3-4B-Thinking-2507",
    "specialist_code_rl_8b": "IIGroup/X-Coder-RL-Qwen3-8B",
}

OPTIONAL_MODELS: Dict[str, str] = {
    "specialist_r1_distill_8b": "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    "general_8b": "Qwen/Qwen3-8B",
    "strong_teacher_14b": "Qwen/Qwen3-14B",
    "coder_specialist_moe": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "hybrid_arch_4b": "Qwen/Qwen3.5-4B",
}

TRAINING_DATASETS: Dict[str, str] = {
    "math_rlvr": "BytedTsinghua-SIA/DAPO-Math-17k",
    "code_rlvr": "KodCode/KodCode-V1",
    "if_rlvr": "allenai/RLVR-IFeval",
}

BENCHMARK_DATASETS: Dict[str, str] = {
    "math500": "HuggingFaceH4/MATH-500",
    "aime2024": "Maxwell-Jia/AIME_2024",
    "livecodebench": "livecodebench/code_generation_lite",
    "ifeval": "google/IFEval",
}


def load_livecodebench(repo_id: str):
    """Load release_latest data without executing the legacy dataset script."""
    from datasets import Dataset, DatasetDict, Features, Value
    from huggingface_hub import hf_hub_download

    filenames = ["test.jsonl"] + [f"test{i}.jsonl" for i in range(2, 7)]
    files = [
        hf_hub_download(repo_id=repo_id, filename=name, repo_type="dataset")
        for name in filenames
    ]
    # Match the schema declared by the repository's original loader.
    fields = (
        "question_title", "question_content", "platform", "question_id",
        "contest_id", "contest_date", "starter_code", "difficulty",
        "public_test_cases", "private_test_cases", "metadata",
    )
    def generate_examples(file_paths):
        for file_path in file_paths:
            with open(file_path, encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)

    return DatasetDict({"test": Dataset.from_generator(
        generate_examples, gen_kwargs={"file_paths": files},
        features=Features({name: Value("string") for name in fields}),
    )})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Qwen3-4B models, multi-domain OPD/MOPD datasets, and evaluation benchmarks."
    )
    parser.add_argument(
        "--subset",
        choices=["all", "models", "datasets", "benchmarks"],
        default="all",
        help="Which asset category to download.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "downloads"),
        help="Root directory where models and datasets will be saved.",
    )
    parser.add_argument(
        "--include-8b-teacher",
        action="store_true",
        help="Also download Qwen/Qwen3-8B for strong-to-weak single-teacher OPD.",
    )
    parser.add_argument(
        "--hf-mirror",
        action="store_true",
        help="Use https://hf-mirror.com for faster downloads on mainland China servers.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned repositories without downloading.",
    )
    args = parser.parse_args()

    if args.hf_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("[Info] Using HF_ENDPOINT=https://hf-mirror.com")

    root = Path(args.save_dir).expanduser().resolve()
    cache_root = root / ".cache" / "huggingface"
    # Configure before importing either library: both read paths at import time.
    os.environ["HF_HOME"] = str(cache_root)
    os.environ["HF_HUB_CACHE"] = str(cache_root / "hub")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(cache_root / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(cache_root / "datasets")
    os.environ["HF_XET_CACHE"] = str(cache_root / "xet")
    print(f"[Info] Hugging Face cache: {cache_root}")
    models_to_fetch: List[str] = [
        RECOMMENDED_MODELS["student_base"],
        RECOMMENDED_MODELS["student_hybrid"],
        RECOMMENDED_MODELS["specialist_if"],
        RECOMMENDED_MODELS["specialist_math_reasoning"],
        RECOMMENDED_MODELS["specialist_code_rl_8b"],
    ]
    if args.include_8b_teacher:
        models_to_fetch.append(OPTIONAL_MODELS["specialist_r1_distill_8b"])

    print("=== Planned OPD-Lab Asset Manifest ===")
    if args.subset in ("all", "models"):
        print("\n[Models]")
        for m in models_to_fetch:
            print(f"  - {m}  ->  {root / 'models' / m.split('/')[-1]}")
    if args.subset in ("all", "datasets"):
        print("\n[Training Datasets]")
        for k, ds in TRAINING_DATASETS.items():
            print(f"  - ({k}) {ds}  ->  {root / 'datasets' / k}")
    if args.subset in ("all", "benchmarks"):
        print("\n[Evaluation Benchmarks]")
        for k, bm in BENCHMARK_DATASETS.items():
            print(f"  - ({k}) {bm}  ->  {root / 'benchmarks' / k}")

    if args.dry_run:
        print("\n[Dry Run] Exiting without downloading.")
        return

    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    if args.subset in ("all", "models"):
        for repo_id in models_to_fetch:
            target = root / "models" / repo_id.split("/")[-1]
            print(f"\n>>> Downloading model {repo_id} -> {target} ...")
            snapshot_download(repo_id=repo_id, local_dir=str(target))

    if args.subset in ("all", "datasets"):
        for alias, repo_id in TRAINING_DATASETS.items():
            target = root / "datasets" / alias
            print(f"\n>>> Downloading training dataset {repo_id} -> {target} ...")
            ds = load_dataset(repo_id)
            ds.save_to_disk(str(target))

    if args.subset in ("all", "benchmarks"):
        for alias, repo_id in BENCHMARK_DATASETS.items():
            target = root / "benchmarks" / alias
            print(f"\n>>> Downloading benchmark {repo_id} -> {target} ...")
            ds = load_livecodebench(repo_id) if alias == "livecodebench" else load_dataset(repo_id)
            ds.save_to_disk(str(target))

    print("\nAll requested assets downloaded successfully.")


if __name__ == "__main__":
    main()
