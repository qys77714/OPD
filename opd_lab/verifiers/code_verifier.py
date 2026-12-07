from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

from opd_lab.verifiers.math_verifier import strip_thinking_trace


CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def extract_python_code(response: str) -> str:
    """Extracts the last fenced Python code block after stripping `<think>` traces."""
    visible = strip_thinking_trace(response)
    if not visible:
        return ""
    blocks = CODE_BLOCK_RE.findall(visible)
    if blocks:
        return blocks[-1].strip()
    return visible.strip()


def _normalize_stdout(s: str) -> str:
    lines = [line.rstrip() for line in s.strip().splitlines()]
    return "\n".join(lines).strip()


def verify_code_response(
    response: str,
    test_code: str = "",
    timeout_sec: float = 4.0,
    python_executable: Optional[str] = None,
    stdio_cases: Optional[List[Dict[str, str]]] = None,
    functional_spec: Optional[Dict[str, Any]] = None,
) -> float:
    """
    Executes extracted candidate Python code inside an isolated temporary directory
    with a hard wall-clock timeout. Supports three verification modes:
      1. `test_code`: Python assertion test suite (KodCode-V1 / HumanEval / MBPP).
      2. `stdio_cases`: Standard input -> standard output test cases (LiveCodeBench stdin tasks).
      3. `functional_spec`: `{"func_name": str, "cases": [{"input": ..., "output": ...}]}`
         (LiveCodeBench LeetCode `class Solution` tasks).
    Returns 1.0 if all tests pass, else 0.0.
    """
    candidate_code = extract_python_code(response)
    if not candidate_code:
        return 0.0

    py_bin = python_executable or sys.executable
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }

    with tempfile.TemporaryDirectory(prefix="opd_code_eval_") as tmp_dir:
        # Mode 1: Standard input / output competitive programming cases (LiveCodeBench stdin)
        if stdio_cases:
            script_path = os.path.join(tmp_dir, "solution_stdio.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write("from typing import *\nimport sys, math, collections, heapq, bisect, itertools, functools\n\n")
                f.write(candidate_code + "\n")

            per_case_timeout = max(timeout_sec / max(len(stdio_cases), 1), 1.5)
            for case in stdio_cases:
                inp = str(case.get("input", ""))
                expected = _normalize_stdout(str(case.get("output", "")))
                try:
                    proc = subprocess.run(
                        [py_bin, "-I", script_path],
                        input=inp.encode("utf-8"),
                        cwd=tmp_dir,
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=per_case_timeout,
                        check=False,
                    )
                except (subprocess.TimeoutExpired, OSError):
                    return 0.0
                if proc.returncode != 0:
                    return 0.0
                actual = _normalize_stdout(proc.stdout.decode("utf-8", errors="replace"))
                if actual != expected:
                    return 0.0
            return 1.0

        # Mode 2: LeetCode-style `Solution().<func_name>(*args)` cases (LiveCodeBench functional)
        if functional_spec and functional_spec.get("func_name") and functional_spec.get("cases"):
            func_name = str(functional_spec["func_name"])
            cases_json = json.dumps(functional_spec["cases"])
            harness = (
                "from typing import *\n"
                "import json, math, collections, heapq, bisect, itertools, functools\n\n"
                f"{candidate_code}\n\n"
                "def _opd_run_functional_tests():\n"
                f"    cases = json.loads({cases_json!r})\n"
                "    fn = None\n"
                "    if 'Solution' in globals():\n"
                f"        fn = getattr(Solution(), {func_name!r}, None)\n"
                "    if fn is None:\n"
                f"        fn = globals().get({func_name!r})\n"
                "    assert callable(fn), 'Target function not found'\n"
                "    for c in cases:\n"
                "        raw_lines = [ln for ln in str(c['input']).splitlines() if ln.strip() != '']\n"
                "        args = [json.loads(ln) for ln in raw_lines]\n"
                "        expected = json.loads(str(c['output']).strip())\n"
                "        actual = fn(*args)\n"
                "        if isinstance(actual, tuple):\n"
                "            actual = list(actual)\n"
                "        assert actual == expected, f'{actual!r} != {expected!r}'\n\n"
                "_opd_run_functional_tests()\n"
            )
            script_path = os.path.join(tmp_dir, "solution_func.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(harness)
            try:
                proc = subprocess.run(
                    [py_bin, "-I", script_path],
                    cwd=tmp_dir,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=timeout_sec,
                    check=False,
                )
                return 1.0 if proc.returncode == 0 else 0.0
            except (subprocess.TimeoutExpired, OSError):
                return 0.0

        # Mode 3: Explicit Python assertion / pytest suite (KodCode-V1 uses `from solution import ...` + `def test_*():`)
        if not test_code.strip():
            return 0.0

        sol_path = os.path.join(tmp_dir, "solution.py")
        with open(sol_path, "w", encoding="utf-8") as f:
            f.write("from typing import *\nimport math, collections, heapq, bisect, itertools, functools\n\n")
            f.write(candidate_code + "\n")

        runner_code = (
            "import sys\n"
            f"sys.path.insert(0, {tmp_dir!r})\n"
            "from typing import *\n"
            "from solution import *\n\n"
            f"{test_code}\n\n"
            "# Execute pytest-style `def test_*():` functions if defined\n"
            "_opd_tests = [\n"
            "    _obj for _name, _obj in list(globals().items())\n"
            "    if _name.startswith('test_') and callable(_obj)\n"
            "]\n"
            "for _t_fn in _opd_tests:\n"
            "    _t_fn()\n"
        )
        runner_path = os.path.join(tmp_dir, "test_runner.py")
        with open(runner_path, "w", encoding="utf-8") as f:
            f.write(runner_code)
        try:
            proc = subprocess.run(
                [py_bin, "-I", runner_path],
                cwd=tmp_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout_sec,
                check=False,
            )
            return 1.0 if proc.returncode == 0 else 0.0
        except (subprocess.TimeoutExpired, OSError):
            return 0.0
