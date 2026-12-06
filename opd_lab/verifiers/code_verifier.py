from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from typing import Optional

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


def verify_code_response(
    response: str,
    test_code: str,
    timeout_sec: float = 4.0,
    python_executable: Optional[str] = None,
) -> float:
    """
    Executes extracted candidate Python code combined with `test_code` inside an isolated
    temporary directory with a hard wall-clock timeout. Returns 1.0 on exit code 0, else 0.0.
    """
    if not test_code.strip():
        return 0.0

    candidate_code = extract_python_code(response)
    if not candidate_code:
        return 0.0

    py_bin = python_executable or sys.executable
    script_text = (
        f"{candidate_code}\n\n"
        f"# --- Unit Test Harness ---\n"
        f"{test_code}\n"
    )

    with tempfile.TemporaryDirectory(prefix="opd_code_eval_") as tmp_dir:
        script_path = os.path.join(tmp_dir, "solution_test.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_text)

        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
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
