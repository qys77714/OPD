from __future__ import annotations

import ast
import base64
import json
import pickle
import random
import zlib
from typing import Any, Dict, Iterable, List, Optional

from opd_lab.data.schema import OPDExample


MATH_SYSTEM_PROMPT = (
    "Solve the following mathematics problem step by step. "
    "Keep your reasoning concise and direct, then put your final answer inside \\boxed{}."
)
CODE_SYSTEM_PROMPT = (
    "Write a clean, correct Python 3 solution to the following problem. "
    "Enclose your executable Python code inside a ```python ... ``` block."
)
IF_SYSTEM_PROMPT = (
    "Follow every formatting, length, keyword, and structural instruction in the user's request strictly and concisely."
)


def convert_dapo_math_record(row: Dict[str, Any], idx: int) -> Optional[OPDExample]:
    """
    Converts a row from `BytedTsinghua-SIA/DAPO-Math-17k` or `open-r1/DAPO-Math-17k-Processed`
    or `HuggingFaceH4/MATH-500` or `Maxwell-Jia/AIME_2024`.
    """
    prompt = ""
    if isinstance(row.get("prompt"), list):
        for msg in row["prompt"]:
            if isinstance(msg, dict) and msg.get("role") == "user":
                prompt = str(msg.get("content", ""))
    elif isinstance(row.get("prompt"), str):
        prompt = row["prompt"]
    elif "problem" in row:
        prompt = str(row["problem"])
    elif "Problem" in row:
        prompt = str(row["Problem"])
    elif "question" in row:
        prompt = str(row["question"])

    if not prompt.strip():
        return None

    gt = ""
    if isinstance(row.get("reward_model"), dict):
        gt = str(row["reward_model"].get("ground_truth", ""))
    elif "answer" in row:
        gt = str(row["answer"])
    elif "Answer" in row:
        gt = str(row["Answer"])
    elif "solution" in row and "\\boxed" in str(row["solution"]):
        gt = str(row["solution"])

    solution_hint = str(row.get("solution") or row.get("Solution") or f"The verified final answer is \\boxed{{{gt}}}.")

    return OPDExample(
        id=f"math_{idx}",
        domain="math",
        prompt=prompt.strip(),
        ground_truth=gt.strip(),
        verifier_spec={"type": "math_boxed", "target": gt.strip()},
        privileged_hint=solution_hint,
        system_prompt=MATH_SYSTEM_PROMPT,
        metadata={"source": str(row.get("data_source", "math_hf"))},
    )


def convert_kodcode_record(row: Dict[str, Any], idx: int) -> Optional[OPDExample]:
    """
    Converts a row from `KodCode/KodCode-V1` or similar verifiable Python coding datasets.
    """
    prompt = str(row.get("question") or row.get("prompt") or row.get("problem") or "").strip()
    test_code = str(row.get("test") or row.get("test_code") or row.get("unit_tests") or "").strip()
    solution = str(row.get("solution") or row.get("canonical_solution") or "").strip()
    if not prompt:
        return None

    # Include test function signature hint if KodCode provides test_info
    test_info = row.get("test_info")
    if isinstance(test_info, list) and test_info:
        fn_names = [str(item.get("function_name", "")) for item in test_info if isinstance(item, dict)]
        fn_names = [f for f in fn_names if f]
        if fn_names and fn_names[0] not in prompt:
            prompt = f"{prompt}\n\nTarget function name: `{fn_names[0]}`"

    return OPDExample(
        id=f"code_{idx}",
        domain="code",
        prompt=prompt,
        ground_truth=solution,
        verifier_spec={
            "type": "python_unit_test",
            "test_code": test_code,
            "timeout_sec": 4.0,
        },
        privileged_hint=solution,
        system_prompt=CODE_SYSTEM_PROMPT,
        metadata={"source": str(row.get("subset", "kodcode"))},
    )


def _decode_lcb_test_cases(raw_field: Any) -> List[Dict[str, Any]]:
    if not raw_field:
        return []
    if isinstance(raw_field, list):
        return [x for x in raw_field if isinstance(x, dict)]
    s = str(raw_field).strip()
    if not s:
        return []
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass
    # LiveCodeBench v2-v6 stores private_test_cases as base64(zlib(pickle(json_str)))
    try:
        decompressed = zlib.decompress(base64.b64decode(s.encode("utf-8")))
        unpickled = pickle.loads(decompressed)
        parsed = json.loads(unpickled) if isinstance(unpickled, (str, bytes)) else unpickled
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass
    return []


def convert_livecodebench_record(
    row: Dict[str, Any],
    idx: int,
    max_cases: int = 12,
) -> Optional[OPDExample]:
    """
    Converts a row from `livecodebench/code_generation_lite` (saved via `download_assets.py`)
    into an executable `OPDExample` supporting both stdin/stdout and LeetCode functional tasks.
    """
    content = str(row.get("question_content") or "").strip()
    if not content:
        return None

    starter = str(row.get("starter_code") or "").strip()
    meta_raw = row.get("metadata")
    meta: Dict[str, Any] = {}
    if isinstance(meta_raw, str) and meta_raw.strip():
        try:
            meta = json.loads(meta_raw)
        except Exception:
            meta = {}
    elif isinstance(meta_raw, dict):
        meta = meta_raw

    func_name = meta.get("func_name")
    pub_cases = _decode_lcb_test_cases(row.get("public_test_cases"))
    priv_cases = _decode_lcb_test_cases(row.get("private_test_cases"))
    all_cases = (pub_cases + priv_cases)[:max_cases]
    if not all_cases:
        return None

    clean_cases = [
        {"input": str(c.get("input", "")), "output": str(c.get("output", ""))}
        for c in all_cases
    ]

    if starter:
        prompt = (
            f"{content}\n\n"
            f"Use the following Python starter code signature and enclose your complete solution in ```python ... ```:\n"
            f"```python\n{starter}\n```"
        )
    else:
        prompt = (
            f"{content}\n\n"
            f"Read input from standard input (`sys.stdin`) and print the answer to standard output. "
            f"Enclose your complete Python 3 code in ```python ... ```."
        )

    if func_name:
        vspec: Dict[str, Any] = {
            "type": "livecodebench",
            "functional_spec": {"func_name": str(func_name), "cases": clean_cases},
            "timeout_sec": 8.0,
        }
    else:
        vspec = {
            "type": "livecodebench",
            "stdio_cases": clean_cases,
            "timeout_sec": 8.0,
        }

    qid = str(row.get("question_id") or idx)
    return OPDExample(
        id=f"lcb_{qid}",
        domain="code",
        prompt=prompt,
        ground_truth="",
        verifier_spec=vspec,
        system_prompt=CODE_SYSTEM_PROMPT,
        metadata={
            "source": "livecodebench",
            "platform": str(row.get("platform", "")),
            "difficulty": str(row.get("difficulty", "")),
            "contest_date": str(row.get("contest_date", "")),
        },
    )


_ALLENAI_FUNC_TO_IFEVAL = {
    "validate_json_format": "detectable_format:json_format",
    "validate_word_constraint": "length_constraints:number_words",
    "validate_sentences": "length_constraints:number_sentences",
    "validate_sentence_constraint": "length_constraints:number_sentences",
    "validate_paragraphs": "length_constraints:number_paragraphs",
    "validate_paragraph_constraint": "length_constraints:number_paragraphs",
    "validate_bullets": "detectable_format:number_bullet_lists",
    "validate_bullet_list": "detectable_format:number_bullet_lists",
    "validate_keywords": "keywords:existence",
    "validate_keyword_existence": "keywords:existence",
    "validate_forbidden_words": "keywords:forbidden_words",
    "validate_word_frequency": "keywords:frequency",
    "validate_keyword_frequency": "keywords:frequency",
    "validate_letter_frequency": "keywords:letter_frequency",
    "validate_end": "startend:end_checker",
    "validate_end_phrase": "startend:end_checker",
    "validate_quotation": "startend:quotation",
    "validate_lowercase": "change_case:english_lowercase",
    "validate_all_lowercase": "change_case:english_lowercase",
    "validate_uppercase": "change_case:english_capital",
    "validate_all_uppercase": "change_case:english_capital",
    "validate_no_commas": "punctuation:no_comma",
    "validate_no_comma": "punctuation:no_comma",
    "validate_title": "detectable_format:title",
    "validate_postscript": "detectable_content:postscript",
    "validate_placeholders": "detectable_content:number_placeholders",
    "validate_number_placeholders": "detectable_content:number_placeholders",
    "validate_highlighted_sections": "detectable_format:number_highlighted_sections",
    "validate_highlights": "detectable_format:number_highlighted_sections",
    "validate_two_responses": "combination:two_responses",
    "validate_repeat_prompt": "combination:repeat_prompt",
    "validate_first_word": "first_word:first_word_answer",
    "validate_last_word": "last_word:last_word_answer",
}


def _normalize_allenai_rlvr_entry(entry: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
    fn = str(entry.get("func_name", "")).strip()
    mapped_id = _ALLENAI_FUNC_TO_IFEVAL.get(fn, fn)
    kw = {k: v for k, v in entry.items() if k != "func_name" and v is not None}
    # Normalize AllenAI RLVR-IFeval argument keys (`N`, `quantifier`, `keyword_list`, `word`) to IFEval schema
    if "N" in kw:
        n_val = kw["N"]
        if mapped_id == "length_constraints:number_words":
            kw.setdefault("num_words", n_val)
        elif mapped_id == "length_constraints:number_sentences":
            kw.setdefault("num_sentences", n_val)
        elif mapped_id == "length_constraints:number_paragraphs":
            kw.setdefault("num_paragraphs", n_val)
        elif mapped_id == "detectable_format:number_bullet_lists":
            kw.setdefault("num_bullets", n_val)
        elif mapped_id == "detectable_content:number_placeholders":
            kw.setdefault("num_placeholders", n_val)
        elif mapped_id == "detectable_format:number_highlighted_sections":
            kw.setdefault("num_highlights", n_val)
        else:
            kw.setdefault("frequency", n_val)
    if "quantifier" in kw:
        kw.setdefault("relation", kw["quantifier"])
    if "keyword_list" in kw:
        kw.setdefault("keywords", kw["keyword_list"])
    if "word" in kw:
        kw.setdefault("keyword", kw["word"])
    return mapped_id, kw


def convert_ifeval_record(row: Dict[str, Any], idx: int) -> Optional[OPDExample]:
    """
    Converts a row from `allenai/RLVR-IFeval` (`func_name` JSON or list payload) or `google/IFEval`.
    """
    prompt = ""
    if isinstance(row.get("messages"), list):
        for m in row["messages"]:
            if isinstance(m, dict) and m.get("role") == "user":
                prompt = str(m.get("content", ""))
    elif "prompt" in row:
        prompt = str(row["prompt"])

    if not prompt.strip():
        return None

    # 1. `google/IFEval`: top-level `instruction_id_list` + `kwargs`
    inst_ids: List[str] = list(row.get("instruction_id_list") or [])
    kwargs_list: List[Any] = list(row.get("kwargs") or [])

    # 2. `allenai/RLVR-IFeval`: `ground_truth` is a JSON dict `{"func_name": "...", "N": ...}`
    #    or a JSON/Python-literal list `[{'instruction_id': [...], 'kwargs': [...]}]`
    if not inst_ids and "ground_truth" in row and row["ground_truth"]:
        raw_gt = row["ground_truth"]
        gt_parsed: Any = None
        if isinstance(raw_gt, str):
            try:
                gt_parsed = json.loads(raw_gt)
            except Exception:
                try:
                    gt_parsed = ast.literal_eval(raw_gt)
                except Exception:
                    gt_parsed = None
        else:
            gt_parsed = raw_gt

        entries = gt_parsed if isinstance(gt_parsed, list) else ([gt_parsed] if isinstance(gt_parsed, dict) else [])
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if "func_name" in entry and entry["func_name"]:
                m_id, m_kw = _normalize_allenai_rlvr_entry(entry)
                inst_ids.append(m_id)
                kwargs_list.append(m_kw)
                continue
            sub_ids = entry.get("instruction_id") or entry.get("instruction_id_list") or []
            sub_kws = entry.get("kwargs") or []
            if isinstance(sub_ids, str):
                sub_ids = [sub_ids]
            if isinstance(sub_kws, dict):
                sub_kws = [sub_kws]
            inst_ids.extend(str(x) for x in sub_ids)
            kwargs_list.extend(sub_kws if isinstance(sub_kws, list) else [{}])

    # 3. Fallback: top-level `constraint_type` / `func_name`
    if not inst_ids and (row.get("func_name") or row.get("constraint_type")):
        fn = str(row.get("func_name") or row.get("constraint_type"))
        inst_ids.append(_ALLENAI_FUNC_TO_IFEVAL.get(fn, fn))
        kwargs_list.append({})

    if not inst_ids:
        return None

    # Normalize kwargs entries (strip None values from HuggingFace Arrow schema padding)
    clean_kwargs: List[Dict[str, Any]] = []
    for kw in kwargs_list:
        if isinstance(kw, dict):
            clean_kwargs.append({k: v for k, v in kw.items() if v is not None})
        else:
            clean_kwargs.append({})

    hint_desc = f"Strictly satisfy all constraints: {list(zip(inst_ids, clean_kwargs))}"
    return OPDExample(
        id=f"if_{idx}",
        domain="if",
        prompt=prompt.strip(),
        ground_truth=json.dumps({"instruction_id_list": inst_ids, "kwargs": clean_kwargs}, ensure_ascii=False),
        verifier_spec={
            "type": "ifeval_constraints",
            "instruction_id_list": list(inst_ids),
            "kwargs": clean_kwargs,
        },
        privileged_hint=hint_desc,
        system_prompt=IF_SYSTEM_PROMPT,
        metadata={"source": "ifeval"},
    )


def generate_synthetic_multidomain_examples(
    n_per_domain: int = 50,
    seed: int = 42,
) -> List[OPDExample]:
    """
    Generates a controlled, 100% verifiable multi-domain dataset (Math + Code + Concise IF)
    without requiring external network downloads. Useful for:
      1. Immediate pipeline sanity checks & unit testing before large-scale training.
      2. Custom controlled difficulty / sequence-length disparity experiments in MOPD.
    """
    rng = random.Random(seed)
    examples: List[OPDExample] = []

    # 1. Math problems (multi-step arithmetic/algebra/combinatorics with exact integer answers)
    for i in range(n_per_domain):
        a = rng.randint(12, 45)
        b = rng.randint(5, 19)
        c = rng.randint(3, 11)
        d = rng.randint(10, 50)
        ans = (a * b + d) * c - (a + b)
        prompt = (
            f"A research cluster runs {a} worker nodes, each processing {b} batches per hour, "
            f"plus a coordinator node that processes {d} batches per hour. After running for {c} hours, "
            f"{a + b} corrupted batches are discarded. How many valid batches remain in total? "
            f"Show your reasoning step by step and put the final integer inside \\boxed{{}}."
        )
        hint = (
            f"Step 1: Hourly batches = {a} * {b} + {d} = {a * b + d}.\n"
            f"Step 2: After {c} hours = {a * b + d} * {c} = {(a * b + d) * c}.\n"
            f"Step 3: Subtract {a + b} discarded batches = {ans}.\n"
            f"Final Answer: \\boxed{{{ans}}}"
        )
        examples.append(
            OPDExample(
                id=f"syn_math_{i}",
                domain="math",
                prompt=prompt,
                ground_truth=str(ans),
                verifier_spec={"type": "math_boxed", "target": str(ans)},
                privileged_hint=hint,
                teacher_response=hint,
                system_prompt=MATH_SYSTEM_PROMPT,
                metadata={"source": "synthetic_math"},
            )
        )

    # 2. Code problems (verifiable Python functions with unit tests)
    code_templates = [
        (
            "weighted_moving_sum",
            "Write a Python function `weighted_moving_sum(nums: list[int], k: int) -> list[int]` "
            "that returns, for every contiguous window of length `k`, the sum `1*w[0] + 2*w[1] + ... + k*w[k-1]`. "
            "If `k <= 0` or `k > len(nums)`, return `[]`.",
            "```python\ndef weighted_moving_sum(nums: list[int], k: int) -> list[int]:\n"
            "    if k <= 0 or k > len(nums):\n"
            "        return []\n"
            "    out = []\n"
            "    for i in range(len(nums) - k + 1):\n"
            "        out.append(sum((j + 1) * nums[i + j] for j in range(k)))\n"
            "    return out\n```",
            "assert weighted_moving_sum([1, 2, 3, 4], 2) == [5, 8, 11]\n"
            "assert weighted_moving_sum([5, 1, 2], 3) == [13]\n"
            "assert weighted_moving_sum([1, 2], 5) == []\n",
        ),
        (
            "count_balanced_pairs",
            "Write a Python function `count_balanced_pairs(nums: list[int], target: int) -> int` "
            "that counts the number of index pairs `(i, j)` with `0 <= i < j < len(nums)` such that `nums[i] + nums[j] == target`.",
            "```python\ndef count_balanced_pairs(nums: list[int], target: int) -> int:\n"
            "    seen = {}\n"
            "    ans = 0\n"
            "    for x in nums:\n"
            "        ans += seen.get(target - x, 0)\n"
            "        seen[x] = seen.get(x, 0) + 1\n"
            "    return ans\n```",
            "assert count_balanced_pairs([1, 5, 7, -1, 5], 6) == 3\n"
            "assert count_balanced_pairs([2, 2, 2], 4) == 3\n"
            "assert count_balanced_pairs([], 0) == 0\n",
        ),
        (
            "run_length_Alternating",
            "Write a Python function `longest_alternating_parity(nums: list[int]) -> int` "
            "that returns the length of the longest contiguous subarray where adjacent elements have alternating even/odd parity.",
            "```python\ndef longest_alternating_parity(nums: list[int]) -> int:\n"
            "    if not nums:\n"
            "        return 0\n"
            "    best = cur = 1\n"
            "    for i in range(1, len(nums)):\n"
            "        if (nums[i] % 2) != (nums[i - 1] % 2):\n"
            "            cur += 1\n"
            "            best = max(best, cur)\n"
            "        else:\n"
            "            cur = 1\n"
            "    return best\n```",
            "assert longest_alternating_parity([1, 2, 3, 4, 4, 5]) == 4\n"
            "assert longest_alternating_parity([2, 4, 6]) == 1\n"
            "assert longest_alternating_parity([]) == 0\n",
        ),
    ]
    for i in range(n_per_domain):
        fn_name, prompt, sol, tests = code_templates[i % len(code_templates)]
        examples.append(
            OPDExample(
                id=f"syn_code_{i}",
                domain="code",
                prompt=f"{prompt} (Variant #{i + 1})",
                ground_truth=sol,
                verifier_spec={"type": "python_unit_test", "test_code": tests, "timeout_sec": 3.0},
                privileged_hint=sol,
                teacher_response=sol,
                system_prompt=CODE_SYSTEM_PROMPT,
                metadata={"source": "synthetic_code", "fn": fn_name},
            )
        )

    # 3. Concise Instruction-Following (IF) tasks with programmatic constraint rules
    topics = ["distributed caching", "gradient clipping", "solar desalination", "urban reforestation", "RISC-V pipelines"]
    keywords_pool = [["latency", "throughput"], ["stability", "norm"], ["membrane", "brine"], ["canopy", "carbon"], ["stages", "hazard"]]
    forbidden_pool = ["obviously", "basically", "very", "simply", "literally"]

    for i in range(n_per_domain):
        t_idx = i % len(topics)
        topic = topics[t_idx]
        req_kw = keywords_pool[t_idx]
        forbid = forbidden_pool[t_idx]
        max_words = 60
        prompt = (
            f"Write a concise summary of {topic} in at most {max_words} words. "
            f"You must include both keywords '{req_kw[0]}' and '{req_kw[1]}' (case-insensitive), "
            f"do NOT use the word '{forbid}', and end your response with '[END]'."
        )
        inst_ids = [
            "length_constraints:number_words",
            "keywords:existence",
            "keywords:forbidden_words",
            "startend:end_checker",
        ]
        kwargs = [
            {"relation": "less than", "num_words": max_words + 1},
            {"keywords": req_kw},
            {"forbidden_words": [forbid]},
            {"end_phrase": "[END]"},
        ]
        ref_resp = (
            f"Modern {topic} balances {req_kw[0]} and {req_kw[1]} through careful engineering "
            f"and adaptive resource control under real-world operational constraints. [END]"
        )
        examples.append(
            OPDExample(
                id=f"syn_if_{i}",
                domain="if",
                prompt=prompt,
                ground_truth=json.dumps({"instruction_id_list": inst_ids, "kwargs": kwargs}),
                verifier_spec={
                    "type": "ifeval_constraints",
                    "instruction_id_list": inst_ids,
                    "kwargs": kwargs,
                },
                privileged_hint=ref_resp,
                teacher_response=ref_resp,
                system_prompt=IF_SYSTEM_PROMPT,
                metadata={"source": "synthetic_if"},
            )
        )

    return examples
