#!/usr/bin/env python3
"""Reproduce math_2194 boundary scoring and resident-teacher GPU benchmarks."""
from __future__ import annotations

import argparse
import contextlib
import gc
from dataclasses import replace
import io
import json
import logging
from pathlib import Path
import statistics
import sys
import time
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opd_lab.env_setup import configure_local_caches
configure_local_caches()

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from opd_lab.config import TeacherSpec
from opd_lab.data.schema import load_jsonl
from opd_lab.models.rollout import (
    RolloutBatch, apply_qwen_chat_template, forward_response_logprobs_microbatched,
)
from opd_lab.models.teacher_pool import MultiTeacherPool

ROOT = Path(__file__).resolve().parents[1]


def stats(values):
    a = np.asarray(values, dtype=float)
    return {"n": int(a.size), "mean": float(a.mean()), "std": float(a.std()),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
            "min": float(a.min()), "max": float(a.max()),
            "abs_gt10_fraction": float((np.abs(a) > 10).mean())}


def tokenizer():
    return AutoTokenizer.from_pretrained(ROOT / "downloads/models/Qwen3-4B", local_files_only=True)


def pack_rollout(tok, examples, responses, max_prompt_length=1024):
    prompts = [apply_qwen_chat_template(tok, e.build_student_messages(),
               enable_thinking=e.domain != "if")[-max_prompt_length:] for e in examples]
    p, r = max(map(len, prompts)), max(map(len, responses))
    ids = torch.full((len(examples), p + r), tok.pad_token_id, dtype=torch.long)
    attn = torch.zeros_like(ids)
    mask = torch.zeros((len(examples), r))
    for i, (prompt, response) in enumerate(zip(prompts, responses)):
        ids[i, p-len(prompt):p] = torch.tensor(prompt)
        ids[i, p:p+len(response)] = torch.tensor(response)
        attn[i, p-len(prompt):p+len(response)] = 1
        mask[i, :len(response)] = 1
    return RolloutBatch(ids, attn, ids[:, p:].clone(), mask, torch.zeros_like(mask),
                        list(map(len, prompts)), [tok.decode(x) for x in responses], examples)


def math_alignment(device):
    tok = tokenizer()
    prior = json.loads((ROOT / "docs/diagnostics/diagnostics_logprob_alignment.json").read_text())["math"]
    ex = next(e for e in load_jsonl(ROOT / "data/processed/train_mixed.jsonl") if e.id == "math_2194")
    response = tok.encode(prior["sample_text"], add_special_tokens=False)
    assert len(response) == prior["response_len"] == 128
    rollout = pack_rollout(tok, [ex], [response])
    student = AutoModelForCausalLM.from_pretrained(
        ROOT / "downloads/models/Qwen3-4B", dtype=torch.bfloat16,
        attn_implementation="sdpa", local_files_only=True,
    ).to(device).eval()
    rollout.behavior_logprobs = forward_response_logprobs_microbatched(
        student, rollout.input_ids.to(device), rollout.attention_mask.to(device), len(response),
        micro_batch_size=1,
    )["token_logprobs"].cpu()
    del student
    gc.collect()
    torch.cuda.empty_cache()
    spec = TeacherSpec("math", str(ROOT / "downloads/models/Qwen3-4B-Thinking-2507"),
                       device=device, enable_thinking=True)
    pool = MultiTeacherPool({"math": spec}, tok, max_prompt_length=1024)
    model = pool.models["math"]
    teacher_prompt = apply_qwen_chat_template(pool.tokenizers["math"], ex.build_student_messages(),
                                              enable_thinking=True)
    variants = {}
    for name, prompt in [
        ("previous_clipped_and_duplicated", teacher_prompt[-max(rollout.prompt_lengths):]),
        ("full_prompt_still_duplicated", teacher_prompt[-1024:]),
    ]:
        ids = torch.tensor([prompt + response], device=device)
        variants[name] = forward_response_logprobs_microbatched(
            model, ids, torch.ones_like(ids), len(response), micro_batch_size=1,
        )["token_logprobs"].cpu()[0]
    fixed = pool.score_rollouts_routed(rollout)
    variants["fixed"] = fixed["token_logprobs"][0]
    mask = fixed["score_mask"][0].bool()
    behavior = rollout.behavior_logprobs[0]
    result = {
        "example": ex.to_dict(), "response_ids": response, "response_text": prior["sample_text"],
        "student_prompt_ids": rollout.input_ids[0, :-len(response)].tolist(),
        "teacher_full_prompt_ids": teacher_prompt,
        "student_prompt_len": rollout.prompt_lengths[0], "teacher_prompt_len": len(teacher_prompt),
        "overlap_tokens": int((~mask).sum()), "score_mask": fixed["score_mask"][0].tolist(),
        "student_logprobs": behavior.tolist(), "variants": {},
    }
    for name, lp in variants.items():
        gap = lp - behavior
        active = mask if name == "fixed" else torch.ones_like(mask)
        result["variants"][name] = {"gap_stats": stats(gap[active]),
            "boundary_gaps": gap[:2].tolist(), "logprobs": lp.tolist(),
            "minimum_token_index": int(torch.where(active, gap, float("inf")).argmin())}
    print(json.dumps({k: v for k, v in result.items() if k in [
        "overlap_tokens", "student_prompt_len", "teacher_prompt_len"]}, ensure_ascii=False), flush=True)
    for name, v in result["variants"].items():
        print(name, v["gap_stats"], "boundary gaps", v["boundary_gaps"], flush=True)
    return result


def benchmark_rollout(tok, response_len, full_prompts=False):
    data = load_jsonl(ROOT / "data/processed/train_mixed.jsonl")
    evidence = json.loads((ROOT / "docs/diagnostics/diagnostics_logprob_alignment.json").read_text())
    examples, responses = [], []
    for domain in ["math", "code", "if"]:
        domain_items = [e for e in data if e.domain == domain]
        examples.extend(domain_items[:3])
        # Fixed-length stress workload, NOT an accuracy evaluation. Repeat stored
        # real response IDs so every teacher sees the same 1024-token target count.
        ids = tok.encode(evidence[domain]["sample_text"], add_special_tokens=False)
        ids = (ids * ((response_len + len(ids) - 1) // len(ids)))[:response_len]
        responses.extend([ids] * 3)
    # Include an actual long code prompt to exercise the configured prompt cap.
    examples[3] = max((e for e in data if e.domain == "code"), key=lambda e: len(e.prompt))
    if full_prompts:
        for i, ex in enumerate(examples):
            prompt = ex.prompt
            while len(apply_qwen_chat_template(tok, replace(ex, prompt=prompt).build_student_messages(),
                                               enable_thinking=ex.domain != "if")) < 1024:
                prompt += "\n" + prompt
            examples[i] = replace(ex, prompt=prompt)
    return pack_rollout(tok, examples, responses)


def benchmark(device, repeats, response_len, full_prompts=False):
    torch.cuda.set_device(device)
    tok = tokenizer()
    rollout = benchmark_rollout(tok, response_len, full_prompts)
    results = {}
    for label, code_quant, if_quant in [("double_int8", "8bit", "8bit"),
                                       ("bf16_if_nf4_code", "4bit", None)]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        free, total = torch.cuda.mem_get_info(device)
        external = total - free - torch.cuda.memory_reserved(device)
        specs = {
            "math": TeacherSpec("math", str(ROOT / "downloads/models/Qwen3-4B-Thinking-2507"),
                                device=device, enable_thinking=True),
            "code": TeacherSpec("code", str(ROOT / "downloads/models/X-Coder-RL-Qwen3-8B"),
                                device=device, quantization=code_quant, enable_thinking=True),
            "if": TeacherSpec("if", str(ROOT / "downloads/models/Qwen3-4B-Instruct-2507"),
                              device=device, quantization=if_quant, enable_thinking=False),
        }
        buffer = io.StringIO()
        handler = logging.StreamHandler(buffer)
        logging.getLogger().addHandler(handler)
        try:
            with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stderr(buffer):
                warnings.simplefilter("always")
                load_start = time.perf_counter()
                pool = MultiTeacherPool(specs, tok, max_prompt_length=1024)
                torch.cuda.synchronize(device)
                load_sec = time.perf_counter() - load_start
                load_peak = torch.cuda.max_memory_allocated(device) / 2**30
                allocated = torch.cuda.memory_allocated(device) / 2**30
                resident_used = (total - torch.cuda.mem_get_info(device)[0]) / 2**30
                torch.cuda.reset_peak_memory_stats(device)
                # One warmup routed step, then synchronized wall-clock timings.
                out = pool.score_rollouts_routed(rollout)
                del out
                torch.cuda.synchronize(device)
                times = []
                for _ in range(repeats):
                    torch.cuda.synchronize(device)
                    start = time.perf_counter()
                    out = pool.score_rollouts_routed(rollout)
                    torch.cuda.synchronize(device)
                    times.append(time.perf_counter() - start)
                    del out
                alloc_peak = torch.cuda.max_memory_allocated(device) / 2**30
                reserved_peak = torch.cuda.max_memory_reserved(device) / 2**30
                warning_messages = [str(w.message) for w in caught]
        finally:
            logging.getLogger().removeHandler(handler)
        messages = buffer.getvalue()
        matmul_messages = [line for line in messages.splitlines() + warning_messages
                           if "MatMul8bitLt" in line]
        results[label] = {
            "device": device, "batch_size": len(rollout.examples),
            "prompt_lengths": rollout.prompt_lengths,
            "max_prompt_length": 1024, "response_len": response_len, "full_prompt_stress": full_prompts, "scoring_micro_batch_size": 2,
            "repetitions": repeats, "load_sec": load_sec,
            "resident_allocated_gib": allocated, "resident_device_used_gib": resident_used,
            "load_peak_allocated_gib": load_peak,
            "score_peak_allocated_gib": alloc_peak, "score_peak_reserved_gib": reserved_peak,
            "external_device_memory_gib": external / 2**30,
            "score_peak_device_used_upper_bound_gib": reserved_peak + external / 2**30,
            "step_times_sec": times, "median_step_sec": statistics.median(times),
            "matmul8bitlt_warning_count": len(matmul_messages),
            "matmul8bitlt_warning_examples": list(dict.fromkeys(matmul_messages))[:3],
        }
        print(label, json.dumps(results[label], ensure_ascii=False), flush=True)
        del pool
        gc.collect()
        torch.cuda.empty_cache()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["math", "benchmark"])
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--response-len", type=int, default=1024)
    parser.add_argument("--full-prompts", action="store_true", help="Stress all prompts at the 1024-token cap")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = math_alignment(args.device) if args.mode == "math" else benchmark(
        args.device, args.repeats, args.response_len, args.full_prompts)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
