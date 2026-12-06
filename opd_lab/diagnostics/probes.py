from __future__ import annotations

from typing import Dict, Mapping

import numpy as np


def compute_cross_teacher_disagreement_stats(
    teacher_logprobs_by_domain: Mapping[str, np.ndarray],
    loss_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Diagnostic probe reproducing **Open-MOPD Section 3 ("Disproving the Gradient Conflict Myth")**:
    Evaluates multiple domain teachers on the SAME student rollout tokens and measures pairwise
    token-level log-probability disagreement |log pi_{T_a}(y_t) - log pi_{T_b}(y_t)| in nats.

    Open-MOPD empirical reference:
      - Mean pairwise disagreement is surprisingly small (~0.12–0.25 nats on shared tokens),
      - Fraction of tokens with disagreement > 1.0 nat is very low (< 1%–3%),
      demonstrating that naive MOPD fails primarily due to *token-budget starvation* rather than
      destructive cross-teacher gradient conflict!
    """
    domains = sorted(teacher_logprobs_by_domain.keys())
    mask = np.asarray(loss_mask, dtype=bool)
    if len(domains) < 2 or not np.any(mask):
        return {
            "probe/mean_teacher_disagreement_nats": 0.0,
            "probe/frac_tokens_gt_1nat": 0.0,
        }

    diffs = []
    pair_stats: Dict[str, float] = {}
    for i in range(len(domains)):
        for j in range(i + 1, len(domains)):
            da, db = domains[i], domains[j]
            lp_a = np.asarray(teacher_logprobs_by_domain[da], dtype=np.float64)[mask]
            lp_b = np.asarray(teacher_logprobs_by_domain[db], dtype=np.float64)[mask]
            abs_diff = np.abs(lp_a - lp_b)
            diffs.append(abs_diff)
            pair_stats[f"probe/disagree_{da}_vs_{db}_nats"] = float(np.mean(abs_diff))

    all_diffs = np.concatenate(diffs, axis=0)
    return {
        "probe/mean_teacher_disagreement_nats": float(np.mean(all_diffs)),
        "probe/p95_teacher_disagreement_nats": float(np.percentile(all_diffs, 95)),
        "probe/frac_tokens_gt_1nat": float(np.mean(all_diffs > 1.0)),
        **pair_stats,
    }


def compute_staleness_drift_stats(
    current_student_logprobs: np.ndarray,
    rollout_behavior_logprobs: np.ndarray,
    loss_mask: np.ndarray,
) -> Dict[str, float]:
    """
    Measures multi-step off-policy / reward staleness drift across inner mini-batch updates:
        |log pi_theta(y_t) - log pi_old(y_t)|
    Used to verify Open-MOPD's `student_reward_refresh` ablation when `inner_ppo_epochs > 1`.
    """
    mask = np.asarray(loss_mask, dtype=bool)
    if not np.any(mask):
        return {"probe/staleness_mean_abs_logprob_drift": 0.0}
    cur = np.asarray(current_student_logprobs, dtype=np.float64)[mask]
    old = np.asarray(rollout_behavior_logprobs, dtype=np.float64)[mask]
    drift = np.abs(cur - old)
    return {
        "probe/staleness_mean_abs_logprob_drift": float(np.mean(drift)),
        "probe/staleness_max_abs_logprob_drift": float(np.max(drift)),
    }


def compute_token_share_gini(token_shares: Mapping[str, float]) -> float:
    """
    Computes the Gini inequality index in [0, 1] over realized domain token shares.
    - 0.0 = perfectly balanced token budget across domains (Open-MOPD goal).
    - High (> 0.45) = severe sequence-length domination (Vanilla MOPD pathology).
    """
    vals = np.array([max(float(v), 0.0) for v in token_shares.values()], dtype=np.float64)
    if vals.size <= 1 or vals.sum() <= 1e-12:
        return 0.0
    vals = np.sort(vals / vals.sum())
    n = vals.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((np.sum((2 * index - n - 1) * vals)) / (n * np.sum(vals)))
