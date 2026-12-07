from __future__ import annotations

import math
import re
from typing import Optional


def strip_thinking_trace(text: str) -> str:
    """
    Removes Qwen3/DeepSeek `<think>...</think>` blocks so verifiers inspect
    the final user-facing answer (especially critical for IFEval & clean answer extraction).
    If an unclosed `<think>` tag is present (truncated rollout), returns text after it or empty.
    """
    if "</think>" in text:
        text = text.split("</think>")[-1]
    elif "<think>" in text:
        return ""
    return text.strip()


def extract_last_boxed(text: str) -> Optional[str]:
    """Extracts content inside the last `\\boxed{...}` or `\\fbox{...}` handling nested braces."""
    idx = text.rfind("\\boxed{")
    prefix_len = 7
    if idx == -1:
        idx = text.rfind("\\fbox{")
        prefix_len = 6
    if idx == -1:
        return None

    start = idx + prefix_len
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def _normalize_latex_expr(expr: str) -> str:
    s = expr.strip()
    s = s.replace("$", "")
    s = re.sub(r"\\(text|mathrm|mathbf)\{([^{}]*)\}", r"\2", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace(",", "").replace(" ", "")
    if s.endswith("."):
        s = s[:-1]
    # Convert simple \frac{a}{b} -> a/b
    frac_match = re.fullmatch(r"(-?)\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
    if frac_match:
        sign, num, den = frac_match.groups()
        s = f"{sign}{num}/{den}"
    return s


def _try_parse_float(s: str) -> Optional[float]:
    try:
        if "/" in s and s.count("/") == 1:
            num_s, den_s = s.split("/")
            den = float(den_s)
            if abs(den) > 1e-12:
                return float(num_s) / den
        return float(s)
    except ValueError:
        return None


def verify_math_response(response: str, ground_truth: str) -> float:
    """
    Verifies a math response against `ground_truth`, returning 1.0 (correct) or 0.0 (incorrect).
    Uses `math_verify` first when installed on the server, with deterministic LaTeX/numeric fallback.
    """
    if not ground_truth.strip():
        return 0.0

    visible = strip_thinking_trace(response)
    if not visible:
        return 0.0
    candidate_src = visible

    # Optional server-side symbolic verification via HuggingFace `math_verify`
    try:
        from math_verify import parse, verify  # type: ignore

        gold_parsed = parse(f"${ground_truth}$" if "\\" in ground_truth else ground_truth)
        pred_parsed = parse(candidate_src)
        if gold_parsed and pred_parsed and verify(gold_parsed, pred_parsed):
            return 1.0
    except Exception:
        pass

    pred_boxed = extract_last_boxed(candidate_src)
    gold_boxed = extract_last_boxed(ground_truth) or ground_truth

    if pred_boxed is None:
        # Fallback: check LAST `Answer: X` pattern (standard in DAPO-Math-17k prompts!)
        matches = re.findall(r"(?:final answer is|answer:)\s*([^\n]+)", candidate_src, flags=re.IGNORECASE)
        if matches:
            raw_ans = matches[-1].strip()
            raw_ans = re.sub(r"^[\*\$`\"'\s]+|[\*\$`\"'\s\.]+$", "", raw_ans)
            pred_boxed = extract_last_boxed(raw_ans) or raw_ans
        else:
            return 0.0

    norm_pred = _normalize_latex_expr(pred_boxed)
    norm_gold = _normalize_latex_expr(gold_boxed)
    if norm_pred == norm_gold:
        return 1.0

    f_pred = _try_parse_float(norm_pred)
    f_gold = _try_parse_float(norm_gold)
    if f_pred is not None and f_gold is not None:
        if math.isclose(f_pred, f_gold, rel_tol=1e-6, abs_tol=1e-6):
            return 1.0

    return 0.0
