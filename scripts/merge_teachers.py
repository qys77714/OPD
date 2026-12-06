#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opd_lab.env_setup import configure_local_caches

configure_local_caches()

from opd_lab.models.merging import merge_checkpoints_state_dicts


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Merge multiple domain-specialist checkpoints in parameter space "
            "(Linear / Task-Arithmetic / TIES) for MOPD Param-Merge baseline & CA-MOPD initialization."
        )
    )
    parser.add_argument("--base", type=str, required=True, help="Base model path (e.g. Qwen/Qwen3-4B-Base or Mix-SFT).")
    parser.add_argument("--specialists", nargs="+", required=True, help="Paths to domain teacher checkpoints.")
    parser.add_argument("--weights", nargs="*", type=float, default=None, help="Optional per-teacher weights.")
    parser.add_argument(
        "--method",
        choices=["linear", "task_arithmetic", "ties"],
        default="task_arithmetic",
    )
    parser.add_argument("--scaling-lambda", type=float, default=0.7)
    parser.add_argument("--ties-density", type=float, default=0.5)
    parser.add_argument("--output", type=str, required=True, help="Output merged HuggingFace model directory.")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f">>> Loading base checkpoint: {args.base}")
    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, device_map="cpu")
    base_sd = base_model.state_dict()

    spec_sds = []
    for sp_path in args.specialists:
        print(f">>> Loading specialist checkpoint: {sp_path}")
        sp_m = AutoModelForCausalLM.from_pretrained(sp_path, torch_dtype=torch.bfloat16, device_map="cpu")
        spec_sds.append(sp_m.state_dict())

    print(f">>> Merging {len(spec_sds)} specialists via method='{args.method}' (lambda={args.scaling_lambda}) ...")
    merged_sd = merge_checkpoints_state_dicts(
        base_state=base_sd,
        specialist_states=spec_sds,
        weights=args.weights,
        method=args.method,
        scaling_lambda=args.scaling_lambda,
        ties_density=args.ties_density,
    )
    base_model.load_state_dict(merged_sd)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"[Done] Saved merged checkpoint to {out_dir}")


if __name__ == "__main__":
    main()
