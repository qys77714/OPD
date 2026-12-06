from __future__ import annotations

from typing import Any, Dict, Mapping

from opd_lab.data.schema import OPDExample
from opd_lab.verifiers.code_verifier import verify_code_response
from opd_lab.verifiers.if_verifier import verify_if_response
from opd_lab.verifiers.math_verifier import verify_math_response


def verify_example_response(example: OPDExample, response: str, strict_if: bool = True) -> float:
    """
    Deterministic domain-dispatched reward / accuracy verifier for RLVR, CA-MOPD, and Evaluation.
    Returns a reward in [0.0, 1.0].
    """
    spec = example.verifier_spec or {}
    vtype = spec.get("type", "")

    if vtype == "math_boxed" or example.domain == "math":
        target = str(spec.get("target") or example.ground_truth)
        return verify_math_response(response, target)

    if vtype in ("python_unit_test", "livecodebench") or example.domain == "code":
        test_code = str(spec.get("test_code", ""))
        timeout = float(spec.get("timeout_sec", 6.0))
        stdio_cases = spec.get("stdio_cases")
        functional_spec = spec.get("functional_spec")
        return verify_code_response(
            response,
            test_code=test_code,
            timeout_sec=timeout,
            stdio_cases=stdio_cases,
            functional_spec=functional_spec,
        )

    if vtype == "ifeval_constraints" or example.domain == "if":
        inst_ids = list(spec.get("instruction_id_list") or [])
        kwargs_list = list(spec.get("kwargs") or [])
        strict_score, frac_score = verify_if_response(response, inst_ids, kwargs_list)
        return strict_score if strict_if else frac_score

    return 0.0


def compute_capability_integration_metrics(
    student_scores: Mapping[str, float],
    teacher_scores: Mapping[str, float],
    base_scores: Mapping[str, float],
) -> Dict[str, Any]:
    """
    Computes the two headline multi-domain integration metrics used in MOPD & Open-MOPD papers:
      1. NCIS (Normalized Capability Integration Score, MOPD):
             mean_{d} [ V_d(student) / V_d(teacher_d) ]
      2. HRR (Headroom Recovery Ratio, Open-MOPD):
             mean_{d} [ (V_d(student) - V_d(base)) / max(V_d(teacher_d) - V_d(base), 1e-4) ]
    """
    domains = sorted(student_scores.keys())
    per_domain_ncis: Dict[str, float] = {}
    per_domain_hrr: Dict[str, float] = {}

    for d in domains:
        s_val = float(student_scores[d])
        t_val = max(float(teacher_scores.get(d, 1.0)), 1e-6)
        b_val = float(base_scores.get(d, 0.0))
        headroom = max(t_val - b_val, 1e-4)

        per_domain_ncis[d] = s_val / t_val
        per_domain_hrr[d] = (s_val - b_val) / headroom

    mean_ncis = sum(per_domain_ncis.values()) / max(len(domains), 1)
    mean_hrr = sum(per_domain_hrr.values()) / max(len(domains), 1)
    mean_raw = sum(float(student_scores[d]) for d in domains) / max(len(domains), 1)

    return {
        "mean_raw_accuracy": mean_raw,
        "ncis": mean_ncis,
        "headroom_recovery_ratio": mean_hrr,
        "per_domain_ncis": per_domain_ncis,
        "per_domain_hrr": per_domain_hrr,
    }
