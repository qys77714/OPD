from __future__ import annotations

import base64
import json
import pickle
import zlib

import numpy as np

from opd_lab.data.converters import (
    convert_ifeval_record,
    convert_livecodebench_record,
    generate_synthetic_multidomain_examples,
)
from opd_lab.verifiers.code_verifier import verify_code_response
from opd_lab.verifiers.composite import (
    compute_capability_integration_metrics,
    verify_example_response,
)
from opd_lab.verifiers.if_verifier import verify_if_response
from opd_lab.verifiers.math_verifier import verify_math_response


def test_math_verifier_handles_thinking_and_boxed():
    resp = "<think>Let us compute 12 * 5 = 60, plus 4 = 64.</think>\nTherefore the answer is \\boxed{64}."
    assert verify_math_response(resp, "64") == 1.0
    assert verify_math_response("Result: \\boxed{\\frac{3}{4}}", "0.75") == 1.0
    assert verify_math_response("<think>Unclosed thinking \\boxed{64}", "64") == 0.0


def test_code_verifier_executes_and_catches_bugs():
    good = "<think>Use simple addition.</think>\n```python\ndef add(a, b):\n    return a + b\n```"
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    tests = "assert add(2, 3) == 5\nassert add(-1, 1) == 0"
    assert verify_code_response(good, tests) == 1.0
    assert verify_code_response(bad, tests) == 0.0


def test_if_verifier_strips_thinking_before_checking_constraints():
    # Forbidden word 'obviously' appears inside <think>, NOT in visible output -> should PASS!
    resp = (
        "<think>Obviously we must keep it short and end with [END].</think>\n"
        "Modern caching improves latency and throughput across distributed services. [END]"
    )
    inst_ids = [
        "length_constraints:number_words",
        "keywords:existence",
        "keywords:forbidden_words",
        "startend:end_checker",
    ]
    kwargs = [
        {"relation": "less than", "num_words": 25},
        {"keywords": ["latency", "throughput"]},
        {"forbidden_words": ["obviously"]},
        {"end_phrase": "[END]"},
    ]
    strict_sc, frac_sc = verify_if_response(resp, inst_ids, kwargs)
    assert strict_sc == 1.0 and frac_sc == 1.0


def test_synthetic_reference_solutions_all_verify_100_percent():
    items = generate_synthetic_multidomain_examples(n_per_domain=6, seed=7)
    assert len(items) == 18
    for ex in items:
        score = verify_example_response(ex, ex.teacher_response)
        assert score == 1.0, f"Reference response failed verification for {ex.id} ({ex.domain})"


def test_mopd_and_open_mopd_integration_metrics():
    base = {"math": 0.40, "code": 0.30, "if": 0.50}
    teachers = {"math": 0.80, "code": 0.70, "if": 0.90}
    # Oracle-matching student recovers 100% headroom and NCIS = 1.0
    perfect = compute_capability_integration_metrics(teachers, teachers, base)
    assert np.isclose(perfect["ncis"], 1.0)
    assert np.isclose(perfect["headroom_recovery_ratio"], 1.0)

    # Halfway student recovers 50% headroom
    mid_student = {"math": 0.60, "code": 0.50, "if": 0.70}
    mid = compute_capability_integration_metrics(mid_student, teachers, base)
    assert np.isclose(mid["headroom_recovery_ratio"], 0.5)


def test_livecodebench_stdio_and_functional_verifiers():
    # 1. Stdin/stdout competitive programming record + compressed private_test_cases
    priv_raw = json.dumps([{"input": "10 25\n", "output": "35\n"}])
    priv_compressed = base64.b64encode(zlib.compress(pickle.dumps(priv_raw))).decode("utf-8")
    stdio_row = {
        "question_id": "abc_001",
        "question_content": "Read two integers and print their sum.",
        "starter_code": "",
        "public_test_cases": json.dumps([{"input": "2 3\n", "output": "5\n"}]),
        "private_test_cases": priv_compressed,
        "metadata": "{}",
    }
    ex_stdio = convert_livecodebench_record(stdio_row, 0)
    assert ex_stdio is not None
    good_stdio = "<think>Read stdin.</think>\n```python\na, b = map(int, sys.stdin.read().split())\nprint(a + b)\n```"
    bad_stdio = "```python\nprint(0)\n```"
    assert verify_example_response(ex_stdio, good_stdio) == 1.0
    assert verify_example_response(ex_stdio, bad_stdio) == 0.0

    # 2. LeetCode functional `class Solution` record
    func_row = {
        "question_id": "lc_001",
        "question_content": "Return the sum of elements in nums.",
        "starter_code": "class Solution:\n    def arraySum(self, nums: List[int]) -> int:",
        "public_test_cases": json.dumps([{"input": "[1, 2, 3]\n", "output": "6"}]),
        "private_test_cases": json.dumps([{"input": "[-5, 5, 10]\n", "output": "10"}]),
        "metadata": json.dumps({"func_name": "arraySum"}),
    }
    ex_func = convert_livecodebench_record(func_row, 1)
    assert ex_func is not None
    good_func = "```python\nclass Solution:\n    def arraySum(self, nums: List[int]) -> int:\n        return sum(nums)\n```"
    assert verify_example_response(ex_func, good_func) == 1.0


def test_kodcode_pytest_import_and_rlvr_ifeval_literal_and_dapo_answer():
    # 1. KodCode-V1 `from solution import ...` + `def test_*():` format
    kodcode_tests = (
        "from solution import cube_val\n"
        "def test_cube_basic():\n"
        "    assert cube_val(3) == 27\n"
        "    assert cube_val(-2) == -8\n"
    )
    good_code = "<think>Cube it.</think>\n```python\ndef cube_val(x: int) -> int:\n    return x ** 3\n```"
    bad_code = "```python\ndef cube_val(x: int) -> int:\n    return x ** 2\n```"
    assert verify_code_response(good_code, kodcode_tests) == 1.0
    assert verify_code_response(bad_code, kodcode_tests) == 0.0

    # 2. allenai/RLVR-IFeval single-quoted Python list ground_truth format
    rlvr_if_row = {
        "messages": [{"role": "user", "content": "Mention cache and end with word brief."}],
        "ground_truth": "[{'instruction_id': ['keywords:existence', 'last_word:last_word_answer'], 'kwargs': [{'keywords': ['cache']}, {'last_word': 'brief'}]}]",
    }
    if_ex = convert_ifeval_record(rlvr_if_row, 0)
    assert if_ex is not None
    assert len(if_ex.verifier_spec["instruction_id_list"]) == 2
    assert verify_example_response(if_ex, "<think>plan</think>Distributed cache keeps responses brief.") == 1.0
    assert verify_example_response(if_ex, "<think>plan</think>Distributed cache is fast.") == 0.0

    # 2b. allenai/RLVR-IFeval `func_name` JSON dict format (validate_word_constraint + validate_json_format)
    rlvr_func_row = {
        "messages": [{"role": "user", "content": "Write at least 5 words."}],
        "ground_truth": '{"func_name": "validate_word_constraint", "N": 5, "quantifier": "at least", "end_phrase": null}',
    }
    if_func_ex = convert_ifeval_record(rlvr_func_row, 1)
    assert if_func_ex is not None
    assert if_func_ex.verifier_spec["instruction_id_list"] == ["length_constraints:number_words"]
    assert verify_example_response(if_func_ex, "One two three four five six.") == 1.0
    assert verify_example_response(if_func_ex, "Too short.") == 0.0

    # 3. DAPO-Math-17k `Answer: 42` last-line format (even if prompt formula was echoed earlier)
    dapo_resp = "<think>Compute 6*7=42.</think>\nNote format Answer: $Answer.\nStep 1: 6*7=42.\nAnswer: 42"
    assert verify_math_response(dapo_resp, "42") == 1.0
