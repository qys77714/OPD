#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opd_lab.env_setup import configure_local_caches

configure_local_caches()

from opd_lab.data.converters import (
    convert_dapo_math_record,
    convert_ifeval_record,
    convert_kodcode_record,
    generate_synthetic_multidomain_examples,
)
from opd_lab.data.schema import OPDExample, save_jsonl


def _load_hf_split(repo_or_disk: str):
    from datasets import load_dataset, load_from_disk

    p = Path(repo_or_disk)
    if p.exists():
        ds = load_from_disk(str(p))
    else:
        ds = load_dataset(repo_or_disk)
    if hasattr(ds, "keys"):
        for preferred in ("train", "test", "validation"):
            if preferred in ds:
                return ds[preferred]
        return ds[next(iter(ds.keys()))]
    return ds


def build_from_hf(
    downloads_dir: Path,
    out_dir: Path,
    n_math: int,
    n_code: int,
    n_if: int,
    eval_per_domain: int,
    seed: int,
) -> None:
    rng = random.Random(seed)

    math_src = downloads_dir / "datasets" / "math_rlvr"
    code_src = downloads_dir / "datasets" / "code_rlvr"
    if_src = downloads_dir / "datasets" / "if_rlvr"

    math_ds = _load_hf_split(str(math_src) if math_src.exists() else "BytedTsinghua-SIA/DAPO-Math-17k")
    code_ds = _load_hf_split(str(code_src) if code_src.exists() else "KodCode/KodCode-V1")
    if_ds = _load_hf_split(str(if_src) if if_src.exists() else "allenai/RLVR-IFeval")

    math_items: List[OPDExample] = []
    seen_math: set[str] = set()
    target_math = (n_math + eval_per_domain) * 2
    for idx, row in enumerate(math_ds):
        ex = convert_dapo_math_record(dict(row), idx)
        if ex is not None and ex.ground_truth and ex.prompt not in seen_math:
            seen_math.add(ex.prompt)
            math_items.append(ex)
        if len(math_items) >= target_math:
            break

    code_items: List[OPDExample] = []
    seen_code: set[str] = set()
    target_code = (n_code + eval_per_domain) * 2
    for idx, row in enumerate(code_ds):
        ex = convert_kodcode_record(dict(row), idx)
        if ex is not None and ex.verifier_spec.get("test_code") and ex.prompt not in seen_code:
            seen_code.add(ex.prompt)
            code_items.append(ex)
        if len(code_items) >= target_code:
            break

    if_items: List[OPDExample] = []
    seen_if: set[str] = set()
    target_if = (n_if + eval_per_domain) * 2
    for idx, row in enumerate(if_ds):
        ex = convert_ifeval_record(dict(row), idx)
        if ex is not None and ex.prompt not in seen_if:
            seen_if.add(ex.prompt)
            if_items.append(ex)
        if len(if_items) >= target_if:
            break

    rng.shuffle(math_items)
    rng.shuffle(code_items)
    rng.shuffle(if_items)

    eval_set = (
        math_items[:eval_per_domain]
        + code_items[:eval_per_domain]
        + if_items[:eval_per_domain]
    )
    train_math = math_items[eval_per_domain : eval_per_domain + n_math]
    train_code = code_items[eval_per_domain : eval_per_domain + n_code]
    train_if = if_items[eval_per_domain : eval_per_domain + n_if]
    train_mixed = train_math + train_code + train_if
    rng.shuffle(train_mixed)

    save_jsonl(train_mixed, out_dir / "train_mixed.jsonl")
    save_jsonl(eval_set, out_dir / "eval_mixed.jsonl")
    save_jsonl(train_math, out_dir / "train_math.jsonl")
    save_jsonl(train_code, out_dir / "train_code.jsonl")
    save_jsonl(train_if, out_dir / "train_if.jsonl")

    print(
        f"[Done] Saved {len(train_mixed)} mixed train examples "
        f"(math={len(train_math)}, code={len(train_code)}, if={len(train_if)}) "
        f"and {len(eval_set)} eval examples to {out_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build unified JSONL datasets for OPD / MOPD / RLVR experiments."
    )
    parser.add_argument(
        "--mode",
        choices=["hf", "synthetic"],
        default="hf",
        help="'hf' converts DAPO-Math-17k + KodCode-V1 + RLVR-IFeval; 'synthetic' generates local verifiable tasks.",
    )
    parser.add_argument("--downloads-dir", type=str, default="downloads")
    parser.add_argument("--out-dir", type=str, default="data/processed")
    parser.add_argument("--n-math", type=int, default=4000)
    parser.add_argument("--n-code", type=int, default=4000)
    parser.add_argument("--n-if", type=int, default=4000)
    parser.add_argument("--eval-per-domain", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.mode == "synthetic":
        total_per_dom = max(args.n_math, 20) + args.eval_per_domain
        all_syn = generate_synthetic_multidomain_examples(n_per_domain=total_per_dom, seed=args.seed)
        by_dom = {"math": [], "code": [], "if": []}
        for ex in all_syn:
            by_dom[ex.domain].append(ex)

        eval_items = (
            by_dom["math"][: args.eval_per_domain]
            + by_dom["code"][: args.eval_per_domain]
            + by_dom["if"][: args.eval_per_domain]
        )
        train_items = (
            by_dom["math"][args.eval_per_domain : args.eval_per_domain + args.n_math]
            + by_dom["code"][args.eval_per_domain : args.eval_per_domain + args.n_code]
            + by_dom["if"][args.eval_per_domain : args.eval_per_domain + args.n_if]
        )
        save_jsonl(train_items, out_dir / "train_mixed.jsonl")
        save_jsonl(eval_items, out_dir / "eval_mixed.jsonl")
        for dom in ("math", "code", "if"):
            dom_train = [x for x in train_items if x.domain == dom]
            save_jsonl(dom_train, out_dir / f"train_{dom}.jsonl")
        print(
            f"[Done] Generated synthetic dataset: train={len(train_items)}, eval={len(eval_items)} in {out_dir}"
        )
    else:
        build_from_hf(
            downloads_dir=Path(args.downloads_dir),
            out_dir=out_dir,
            n_math=args.n_math,
            n_code=args.n_code,
            n_if=args.n_if,
            eval_per_domain=args.eval_per_domain,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
