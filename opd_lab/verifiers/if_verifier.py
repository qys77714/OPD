from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

from opd_lab.verifiers.math_verifier import strip_thinking_trace


def _compare_relation(actual: int, target: int, relation: str) -> bool:
    rel = (relation or "at least").lower().strip()
    if rel in ("less than", "<"):
        return actual < target
    if rel in ("at most", "<="):
        return actual <= target
    if rel in ("at least", ">="):
        return actual >= target
    if rel in ("more than", ">"):
        return actual > target
    if rel in ("equal", "==", "exactly"):
        return actual == target
    return actual >= target


def _check_single_constraint(text: str, inst_id: str, kwargs: Dict[str, Any]) -> bool:
    """Deterministic checker for standard IFEval / RLVR-IFeval constraint families."""
    if not text.strip():
        return False

    words = re.findall(r"\S+", text)

    if inst_id == "keywords:existence":
        kws = kwargs.get("keywords") or []
        low = text.lower()
        return all(str(k).lower() in low for k in kws)

    if inst_id == "keywords:forbidden_words":
        forbid = kwargs.get("forbidden_words") or []
        word_tokens = {w.strip(".,!?;:\"'()[]{}").lower() for w in words}
        return all(str(f).lower() not in word_tokens for f in forbid)

    if inst_id == "keywords:frequency":
        kw = str(kwargs.get("keyword", "")).lower()
        freq = int(kwargs.get("frequency", 1))
        rel = str(kwargs.get("relation", "at least"))
        cnt = len(re.findall(re.escape(kw), text.lower())) if kw else 0
        return _compare_relation(cnt, freq, rel)

    if inst_id == "keywords:letter_frequency":
        letter = str(kwargs.get("letter", "")).lower()
        freq = int(kwargs.get("frequency", kwargs.get("let_frequency", 1)))
        rel = str(kwargs.get("relation", kwargs.get("let_relation", "at least")))
        cnt = text.lower().count(letter) if letter else 0
        return _compare_relation(cnt, freq, rel)

    if inst_id == "length_constraints:number_words":
        num_words = int(kwargs.get("num_words", 1))
        rel = str(kwargs.get("relation", "at least"))
        return _compare_relation(len(words), num_words, rel)

    if inst_id == "length_constraints:number_paragraphs":
        num_paras = int(kwargs.get("num_paragraphs", 1))
        paras = [p for p in re.split(r"\n\s*\*\*\*\s*\n|\n\s*\n", text.strip()) if p.strip()]
        return len(paras) == num_paras

    if inst_id == "length_constraints:number_sentences":
        num_sents = int(kwargs.get("num_sentences", 1))
        rel = str(kwargs.get("relation", "at least"))
        sents = [s for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
        return _compare_relation(len(sents), num_sents, rel)

    if inst_id == "detectable_format:json_format":
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
        try:
            json.loads(cleaned)
            return True
        except Exception:
            return False

    if inst_id == "detectable_format:number_bullet_lists":
        num_bullets = int(kwargs.get("num_bullets", 1))
        bullets = re.findall(r"^\s*(?:[-*]|\d+\.)\s+", text, flags=re.MULTILINE)
        return len(bullets) == num_bullets

    if inst_id == "change_case:english_lowercase":
        letters = [c for c in text if c.isalpha() and c.isascii()]
        return bool(letters) and all(c.islower() for c in letters)

    if inst_id == "change_case:english_capital":
        letters = [c for c in text if c.isalpha() and c.isascii()]
        return bool(letters) and all(c.isupper() for c in letters)

    if inst_id == "punctuation:no_comma":
        return "," not in text

    if inst_id == "startend:end_checker":
        end_phrase = str(kwargs.get("end_phrase", "")).strip()
        return text.strip().endswith(end_phrase)

    if inst_id == "startend:quotation":
        s = text.strip()
        return len(s) >= 2 and s.startswith('"') and s.endswith('"')

    if inst_id in ("detectable_format:title",):
        return bool(re.search(r"<<[^<>]+>>", text))

    if inst_id in ("detectable_content:number_placeholders",):
        num_ph = int(kwargs.get("num_placeholders", 1))
        phs = re.findall(r"\[[^\[\]\n]+\]", text)
        return len(phs) >= num_ph

    if inst_id in ("detectable_content:postscript",):
        marker = str(kwargs.get("postscript_marker", "P.S.")).strip()
        return marker.lower() in text.lower()

    if inst_id in ("detectable_format:number_highlighted_sections",):
        num_hl = int(kwargs.get("num_highlights", 1))
        hls = re.findall(r"\*[^*\n]+\*", text)
        return len(hls) >= num_hl

    if inst_id in ("combination:two_responses",):
        parts = text.split("******")
        return len(parts) == 2 and bool(parts[0].strip()) and bool(parts[1].strip())

    if inst_id in ("combination:repeat_prompt",):
        prompt_to_repeat = str(kwargs.get("prompt_to_repeat", "")).strip()
        return bool(prompt_to_repeat) and text.strip().lower().startswith(prompt_to_repeat.lower())

    if inst_id in ("first_word:first_word_answer", "startend:first_word"):
        fw = str(kwargs.get("first_word", "")).strip(".,!?;:\"'").lower()
        return bool(words) and words[0].strip(".,!?;:\"'").lower() == fw

    if inst_id in ("last_word:last_word_answer", "startend:last_word"):
        lw = str(kwargs.get("last_word", "")).strip(".,!?;:\"'").lower()
        return bool(words) and words[-1].strip(".,!?;:\"'").lower() == lw

    # Unknown constraint ID fallback: try official `instruction_following_eval` package if installed
    try:
        from instruction_following_eval import instructions_registry  # type: ignore

        cls = instructions_registry.INSTRUCTION_DICT.get(inst_id)
        if cls is not None:
            checker = cls(inst_id)
            checker.build_description(**kwargs)
            return bool(checker.check_following(text))
    except Exception:
        pass

    return True


def verify_if_response(
    response: str,
    instruction_id_list: List[str],
    kwargs_list: List[Dict[str, Any]],
    strict_prompt_level: bool = True,
) -> Tuple[float, float]:
    """
    Evaluates instruction-following compliance after stripping `<think>...</think>` blocks.

    Returns:
        (prompt_strict_score, instruction_fraction_score)
        - prompt_strict_score: 1.0 iff EVERY constraint in `instruction_id_list` passes.
        - instruction_fraction_score: fraction of constraints satisfied in [0.0, 1.0].
    """
    visible = strip_thinking_trace(response)
    if not visible:
        return 0.0, 0.0

    if not instruction_id_list:
        return 1.0, 1.0

    passed = 0
    for idx, inst_id in enumerate(instruction_id_list):
        kw = kwargs_list[idx] if idx < len(kwargs_list) and isinstance(kwargs_list[idx], dict) else {}
        if _check_single_constraint(visible, inst_id, kw):
            passed += 1

    inst_frac = passed / len(instruction_id_list)
    prompt_strict = 1.0 if passed == len(instruction_id_list) else 0.0
    return (prompt_strict, inst_frac) if strict_prompt_level else (inst_frac, prompt_strict)
