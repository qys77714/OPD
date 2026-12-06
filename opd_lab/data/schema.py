from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class OPDExample:
    """
    Unified training & evaluation item across Single-OPD, OPSD/DAPD, MOPD, and RLVR.

    Fields:
        id: Unique identifier.
        domain: Capability domain ('math', 'code', 'if', or custom).
        prompt: User instruction / problem text.
        ground_truth: Verifiable answer (e.g. boxed answer for math, reference solution for code).
        verifier_spec: Structured payload for deterministic verification (e.g. unit tests or IFEval rules).
        privileged_hint: Privileged solution trace / reference hint C used by OPSD & DAPD self-distillation.
        teacher_response: Optional pre-generated static response from teacher (for Off-Policy SFT or GKD mixing).
        system_prompt: Optional domain-specific system prompt.
        metadata: Source dataset provenance, difficulty pass@k tags, etc.
    """

    id: str
    domain: str
    prompt: str
    ground_truth: str = ""
    verifier_spec: Dict[str, Any] = field(default_factory=dict)
    privileged_hint: str = ""
    teacher_response: str = ""
    system_prompt: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "OPDExample":
        return cls(
            id=str(raw["id"]),
            domain=str(raw.get("domain", "math")),
            prompt=str(raw["prompt"]),
            ground_truth=str(raw.get("ground_truth", "")),
            verifier_spec=dict(raw.get("verifier_spec") or {}),
            privileged_hint=str(raw.get("privileged_hint", "")),
            teacher_response=str(raw.get("teacher_response", "")),
            system_prompt=str(raw.get("system_prompt", "")),
            metadata=dict(raw.get("metadata") or {}),
        )

    def build_student_messages(self) -> List[Dict[str, str]]:
        msgs: List[Dict[str, str]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": self.prompt})
        return msgs

    def build_privileged_teacher_messages(self) -> List[Dict[str, str]]:
        """
        Builds privileged context (x, C) for On-Policy Self-Distillation (OPSD) and DAPD.
        The self-teacher sees both the problem and verified reference solution/hint C,
        then scores the student's on-policy generated tokens y_{1:T}.
        """
        hint = self.privileged_hint or self.teacher_response or self.ground_truth
        priv_block = (
            f"{self.prompt}\n\n"
            f"[Reference Verified Hint / Target Solution (for internal teacher scoring only)]:\n"
            f"{hint}\n\n"
            f"Now solve the original problem step by step clearly and derive the answer without referencing the hint above."
        )
        msgs: List[Dict[str, str]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": priv_block})
        return msgs


def save_jsonl(examples: List[OPDExample], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path, domains: Optional[List[str]] = None) -> List[OPDExample]:
    in_path = Path(path)
    allowed = set(domains) if domains else None
    items: List[OPDExample] = []
    with in_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = OPDExample.from_dict(json.loads(line))
            if allowed is None or ex.domain in allowed:
                items.append(ex)
    return items
