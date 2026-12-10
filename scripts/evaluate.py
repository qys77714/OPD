#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opd_lab.env_setup import configure_local_caches

configure_local_caches()

from opd_lab.config import resolve_model_path
from opd_lab.data.converters import (
    convert_dapo_math_record,
    convert_ifeval_record,
    convert_kodcode_record,
    convert_livecodebench_record,
)
from opd_lab.data.schema import OPDExample, load_jsonl
from opd_lab.models.rollout import generate_on_policy_rollouts
from opd_lab.verifiers.composite import compute_capability_integration_metrics, verify_example_response


def load_benchmark_suite(eval_jsonl: str | None, benchmarks_dir: str | None, max_per_bench: int) -> Dict[str, List[OPDExample]]:
    suites: Dict[str, List[OPDExample]] = {}
    if eval_jsonl and Path(eval_jsonl).exists():
        mixed = load_jsonl(eval_jsonl)
        for ex in mixed:
            suites.setdefault(ex.domain, []).append(ex)

    if benchmarks_dir and Path(benchmarks_dir).exists():
        from datasets import load_from_disk

        b_root = Path(benchmarks_dir)
        if (b_root / "math500").exists():
            ds = load_from_disk(str(b_root / "math500"))
            split = ds["test"] if "test" in ds else ds[next(iter(ds.keys()))]
            suites["math500"] = [
                ex for i, r in enumerate(split) if (ex := convert_dapo_math_record(dict(r), i)) is not None
            ][:max_per_bench]
        if (b_root / "aime2024").exists():
            ds = load_from_disk(str(b_root / "aime2024"))
            split = ds["train"] if "train" in ds else ds[next(iter(ds.keys()))]
            suites["aime2024"] = [
                ex for i, r in enumerate(split) if (ex := convert_dapo_math_record(dict(r), i)) is not None
            ][:max_per_bench]
        if (b_root / "ifeval").exists():
            ds = load_from_disk(str(b_root / "ifeval"))
            split = ds["train"] if "train" in ds else ds[next(iter(ds.keys()))]
            suites["ifeval"] = [
                ex for i, r in enumerate(split) if (ex := convert_ifeval_record(dict(r), i)) is not None
            ][:max_per_bench]
        if (b_root / "livecodebench").exists():
            ds = load_from_disk(str(b_root / "livecodebench"))
            split = ds["test"] if "test" in ds else ds[next(iter(ds.keys()))]
            # Evaluate most recent problems first (chronologically newest tail of LCB)
            total_lcb = len(split)
            start_idx = max(0, total_lcb - max_per_bench)
            lcb_rows = [split[i] for i in range(start_idx, total_lcb)]
            suites["livecodebench"] = [
                ex
                for i, r in enumerate(lcb_rows)
                if (ex := convert_livecodebench_record(dict(r), start_idx + i)) is not None
            ]
    return suites


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate one or multiple checkpoints across Math, Code, and IFEval + compute MOPD NCIS & HRR."
    )
    parser.add_argument("--checkpoints", nargs="+", required=True, help="List of model paths or name=path pairs.")
    parser.add_argument("--eval-jsonl", type=str, default="data/processed/eval_mixed.jsonl")
    parser.add_argument("--benchmarks-dir", type=str, default="downloads/benchmarks")
    parser.add_argument("--max-per-bench", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--enable-thinking", action="store_true", default=True)
    parser.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    parser.add_argument("--teacher-scores", type=str, default='{"math":0.80,"code":0.65,"if":0.82}')
    parser.add_argument("--base-scores", type=str, default='{"math":0.45,"code":0.35,"if":0.50}')
    parser.add_argument("--output-json", type=str, default="outputs/eval_comparison.json")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    suites = load_benchmark_suite(args.eval_jsonl, args.benchmarks_dir, args.max_per_bench)
    if not suites:
        raise FileNotFoundError("No evaluation examples found. Run `scripts/build_dataset.py` first.")

    teacher_ref = json.loads(args.teacher_scores)
    base_ref = json.loads(args.base_scores)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    all_reports: Dict[str, Any] = {}
    for spec in args.checkpoints:
        label, raw_path = spec.split("=", 1) if "=" in spec else (Path(spec).name, spec)
        path = resolve_model_path(raw_path)
        print(f"\n=== Evaluating [{label}] ({path}) ===")
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        adapter_cfg_path = Path(path) / "adapter_config.json"
        if adapter_cfg_path.exists():
            from peft import PeftModel

            with adapter_cfg_path.open("r", encoding="utf-8") as af:
                base_id = resolve_model_path(json.load(af)["base_model_name_or_path"])
            try:
                base_m = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16)
            except TypeError:
                base_m = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16)
            model = PeftModel.from_pretrained(base_m, path).to(device)
        else:
            try:
                model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device)
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to(device)
        model.eval()

        scores_by_suite: Dict[str, float] = {}
        len_by_suite: Dict[str, float] = {}
        for s_name, items in suites.items():
            vals: List[float] = []
            lens: List[float] = []
            use_think = False if s_name in ("if", "ifeval") else args.enable_thinking
            s_temp = 0.6 if use_think else 0.0
            s_top_p = 0.95 if use_think else 1.0
            s_max_tokens = min(args.max_new_tokens, 512) if s_name in ("if", "ifeval") else args.max_new_tokens
            for start in range(0, len(items), args.batch_size):
                chunk = items[start : start + args.batch_size]
                rollout = generate_on_policy_rollouts(
                    student_model=model,
                    tokenizer=tok,
                    prompts=chunk,
                    group_size=1,
                    max_new_tokens=s_max_tokens,
                    temperature=s_temp,
                    top_p=s_top_p,
                    enable_thinking=use_think,
                    gen_micro_batch_size=args.batch_size,
                )
                for i, (ex, txt) in enumerate(zip(rollout.examples, rollout.response_texts)):
                    vals.append(verify_example_response(ex, txt))
                    lens.append(float(rollout.loss_mask[i].sum().item()))
            scores_by_suite[s_name] = float(np.mean(vals))
            len_by_suite[s_name] = float(np.mean(lens))
            print(f"  {s_name:12s}: acc={scores_by_suite[s_name]:.4f} | mean_tokens={len_by_suite[s_name]:.1f}")

        core_domains = {k: v for k, v in scores_by_suite.items() if k in teacher_ref}
        integ = compute_capability_integration_metrics(core_domains, teacher_ref, base_ref) if core_domains else {}
        all_reports[label] = {
            "path": path,
            "scores": scores_by_suite,
            "mean_tokens": len_by_suite,
            "integration": integ,
        }
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2, ensure_ascii=False)

    # Print Markdown comparison table
    suite_cols = sorted(suites.keys())
    header = "| Model | " + " | ".join(suite_cols) + " | NCIS (MOPD) | Headroom Rec. (Open-MOPD) |"
    sep = "|---|" + "|".join(["---:"] * (len(suite_cols) + 2)) + "|"
    print("\n" + header)
    print(sep)
    for label, rep in all_reports.items():
        sc_cells = [f"{rep['scores'].get(c, 0.0) * 100:.1f}%" for c in suite_cols]
        ncis_s = f"{rep['integration'].get('ncis', 0.0):.3f}" if rep["integration"] else "-"
        hrr_s = f"{rep['integration'].get('headroom_recovery_ratio', 0.0) * 100:.1f}%" if rep["integration"] else "-"
        print(f"| {label} | " + " | ".join(sc_cells) + f" | {ncis_s} | {hrr_s} |")


if __name__ == "__main__":
    main()
