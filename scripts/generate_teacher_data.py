#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opd_lab.env_setup import configure_local_caches

configure_local_caches()

from opd_lab.data.schema import OPDExample, load_jsonl, save_jsonl
from opd_lab.models.rollout import generate_on_policy_rollouts
from opd_lab.verifiers.composite import verify_example_response


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "1) Generate verified static teacher responses for Off-Policy SFT / Mix-SFT cold-start / GKD, and "
            "2) Optionally filter prompts by student pass@K difficulty ('medium-hard sweet spot')."
        )
    )
    parser.add_argument("--input", type=str, required=True, help="Input JSONL dataset path.")
    parser.add_argument("--output", type=str, required=True, help="Output enriched/filtered JSONL path.")
    parser.add_argument(
        "--teacher-map",
        nargs="+",
        required=True,
        help="Domain-to-model pairs, e.g. math=Qwen/Qwen3-4B-Thinking-2507 if=Qwen/Qwen3-4B-Instruct-2507",
    )
    parser.add_argument("--student-for-difficulty", type=str, default=None)
    parser.add_argument("--difficulty-k", type=int, default=4)
    parser.add_argument("--min-pass-rate", type=float, default=0.0)
    parser.add_argument("--max-pass-rate", type=float, default=0.90)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--require-verified-teacher", action="store_true")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    teacher_paths: Dict[str, str] = {}
    for pair in args.teacher_map:
        dom, path = pair.split("=", 1)
        teacher_paths[dom.strip()] = path.strip()

    examples = load_jsonl(args.input)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Optional Step A: Student difficulty filtering (drops trivial 100% solved prompts)
    if args.student_for_difficulty:
        print(f">>> Running pass@{args.difficulty_k} difficulty filter with {args.student_for_difficulty} ...")
        s_tok = AutoTokenizer.from_pretrained(args.student_for_difficulty, trust_remote_code=True)
        if s_tok.pad_token_id is None:
            s_tok.pad_token = s_tok.eos_token
        s_model = AutoModelForCausalLM.from_pretrained(
            args.student_for_difficulty, torch_dtype=torch.bfloat16
        ).to(device)
        s_model.eval()

        kept: List[OPDExample] = []
        for start in range(0, len(examples), args.batch_size):
            chunk = examples[start : start + args.batch_size]
            rollout = generate_on_policy_rollouts(
                student_model=s_model,
                tokenizer=s_tok,
                prompts=chunk,
                group_size=args.difficulty_k,
                max_new_tokens=args.max_new_tokens,
                temperature=0.8,
            )
            scores = np.array(
                [verify_example_response(ex, txt) for ex, txt in zip(rollout.examples, rollout.response_texts)]
            ).reshape(len(chunk), args.difficulty_k)
            for ex, row_scores in zip(chunk, scores):
                rate = float(row_scores.mean())
                ex.metadata["student_pass_rate"] = rate
                if args.min_pass_rate <= rate <= args.max_pass_rate:
                    kept.append(ex)
        del s_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f">>> Retained {len(kept)}/{len(examples)} prompts within pass rate [{args.min_pass_rate}, {args.max_pass_rate}].")
        examples = kept

    # Step B: Generate static teacher trajectories per domain (rejection-sampled if requested)
    enriched: List[OPDExample] = []
    by_domain: Dict[str, List[OPDExample]] = {}
    for ex in examples:
        by_domain.setdefault(ex.domain, []).append(ex)

    for dom, dom_examples in by_domain.items():
        model_id = teacher_paths.get(dom) or teacher_paths.get("default")
        if not model_id:
            print(f"[Warn] No teacher specified for domain '{dom}', keeping existing responses.")
            enriched.extend(dom_examples)
            continue

        print(f">>> Generating teacher trajectories for domain='{dom}' ({len(dom_examples)} items) using {model_id} ...")
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        t_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device)
        t_model.eval()
        enable_think = False if dom == "if" else True

        for start in range(0, len(dom_examples), args.batch_size):
            chunk = dom_examples[start : start + args.batch_size]
            rollout = generate_on_policy_rollouts(
                student_model=t_model,
                tokenizer=tok,
                prompts=chunk,
                group_size=1,
                max_new_tokens=args.max_new_tokens,
                temperature=0.6,
                enable_thinking=enable_think,
            )
            for ex, resp_txt in zip(chunk, rollout.response_texts):
                sc = verify_example_response(ex, resp_txt)
                ex.metadata["teacher_verified"] = float(sc)
                if args.require_verified_teacher and sc < 0.99:
                    continue
                ex.teacher_response = resp_txt
                if not ex.privileged_hint:
                    ex.privileged_hint = resp_txt
                enriched.append(ex)

        del t_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    save_jsonl(enriched, args.output)
    print(f"[Done] Saved {len(enriched)} teacher-enriched examples to {args.output}")


if __name__ == "__main__":
    main()
