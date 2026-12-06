from __future__ import annotations

from typing import Optional

import numpy as np


def apply_discount_returns_np(
    token_rewards: np.ndarray,
    loss_mask: np.ndarray,
    gamma: float = 0.0,
) -> np.ndarray:
    """
    Computes discounted token-level returns G_t = sum_{k>=0} gamma^k r_{t+k} over valid response tokens.
    - When `gamma == 0.0` (Thinking Machines Lab OPD & MOPD default):
          G_t = r_t  (pure immediate per-token bandit supervision; zero future variance!).
    - When `gamma > 0.0`: propagates future token KL discrepancies backward along the trajectory.
    """
    rewards = np.asarray(token_rewards, dtype=np.float64)
    mask = np.asarray(loss_mask, dtype=np.float64)
    if gamma <= 0.0:
        return rewards * mask

    bsz, seq_len = rewards.shape
    out = np.zeros_like(rewards, dtype=np.float64)
    for b in range(bsz):
        running = 0.0
        for t in range(seq_len - 1, -1, -1):
            if mask[b, t] > 0.5:
                running = rewards[b, t] + gamma * running
                out[b, t] = running
            else:
                running = 0.0
    return out


def compute_grpo_group_advantages_np(
    outcome_rewards: np.ndarray,
    group_size: int,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Standard GRPO group-relative outcome advantage normalization:
        A_i = (R_i - mean(R_group)) / (std(R_group) + eps)
    Shape: `outcome_rewards` is (B,) where B is divisible by `group_size`.
    """
    r = np.asarray(outcome_rewards, dtype=np.float64)
    if r.ndim != 1 or len(r) % group_size != 0:
        raise ValueError(
            f"Expected 1D rewards of length divisible by group_size={group_size}, got shape {r.shape}"
        )
    grouped = r.reshape(-1, group_size)
    mean = grouped.mean(axis=1, keepdims=True)
    std = grouped.std(axis=1, keepdims=True)
    # Zero out flat groups (all 0 or all 1) so no noisy division occurs
    adv = np.where(std > 1e-8, (grouped - mean) / (std + eps), 0.0)
    return adv.reshape(-1)


def compute_opd_reverse_kl_advantages_np(
    teacher_logprobs: np.ndarray,
    student_logprobs: np.ndarray,
    loss_mask: np.ndarray,
    gamma: float = 0.0,
) -> np.ndarray:
    """
    Core Advantage-OPD / MOPD token-level advantage:
        r_t = log pi_teacher(y_t | x, y_<t) - log pi_student(y_t | x, y_<t)
        A_t = G_t(r, gamma)
    Maximizing E_{y ~ pi_student}[ sum_t pi_theta(y_t)/sg(pi_theta(y_t)) * sg(r_t) ]
    has the exact policy gradient of minimizing per-state Reverse KL D_KL(pi_theta || pi_teacher) when gamma=0.
    """
    r_t = (np.asarray(teacher_logprobs, dtype=np.float64) - np.asarray(student_logprobs, dtype=np.float64))
    return apply_discount_returns_np(r_t, loss_mask, gamma=gamma)


def compute_dapd_token_advantages_np(
    priv_teacher_logprobs: np.ndarray,
    uncond_anchor_logprobs: np.ndarray,
    student_logprobs: np.ndarray,
    loss_mask: np.ndarray,
    anchor_alpha: float = 0.5,
    leakage_threshold: float = 2.5,
) -> np.ndarray:
    """
    Dual-Anchored Policy Distillation (DAPD) advantage estimator fixing OPSD's 'Privilege Illusion':
      - `priv_teacher_logprobs`: log pi_ref(y_t | x, C, y_<t) conditioned on privileged answer/hint C.
      - `uncond_anchor_logprobs`: log pi_ref(y_t | x, y_<t) without privileged hint C.
      - `info_gain`: delta_t = log pi_ref(y_t | x, C, y_<t) - log pi_ref(y_t | x, y_<t).
    When `delta_t > leakage_threshold`, the privileged teacher relies heavily on unseen hint C
    (spurious shortcut / privilege illusion). DAPD bounds the privileged shift relative to the
    matched-information unconditioned anchor:
        effective_target_t = uncond_t + (1 - anchor_alpha) * clip(delta_t, -leakage_threshold, leakage_threshold)
        A_t = (effective_target_t - student_t) * mask_t
    """
    priv = np.asarray(priv_teacher_logprobs, dtype=np.float64)
    uncond = np.asarray(uncond_anchor_logprobs, dtype=np.float64)
    stud = np.asarray(student_logprobs, dtype=np.float64)
    mask = np.asarray(loss_mask, dtype=np.float64)

    delta_info = priv - uncond
    bounded_delta = np.clip(delta_info, -leakage_threshold, leakage_threshold)
    effective_teacher = uncond + (1.0 - anchor_alpha) * bounded_delta
    return (effective_teacher - stud) * mask


def compute_tip_importance_mask_np(
    importance_scores: np.ndarray,
    loss_mask: np.ndarray,
    keep_ratio: float = 1.0,
) -> np.ndarray:
    """
    TIP (Token-Importance-Aware OPD): retains only the top `keep_ratio` fraction of active
    response tokens ranked by `importance_scores` (e.g. |log pi_T - log pi_S| or token entropy).
    """
    mask = np.asarray(loss_mask, dtype=np.float64).copy()
    if keep_ratio >= 0.9999:
        return mask

    scores = np.asarray(importance_scores, dtype=np.float64)
    active_vals = scores[mask > 0.5]
    if active_vals.size == 0:
        return mask

    keep_count = max(1, int(np.ceil(active_vals.size * keep_ratio)))
    threshold = np.partition(active_vals, active_vals.size - keep_count)[active_vals.size - keep_count]
    selected = (scores >= threshold) & (mask > 0.5)
    return selected.astype(np.float64)


def compute_topk_tail_kl_np(
    teacher_topk_logprobs: np.ndarray,
    student_topk_logprobs: np.ndarray,
    mode: str = "reverse_kl",
    jsd_beta: float = 0.5,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Exact simplex-preserving Top-K + Tail-Bucket Divergence (used in `opd_logit_kl` & Qwen3/GKD).
    Given top-K log-probabilities (..., K) for teacher and student on the SAME top-K token indices:
      p_T = [exp(teacher_topk_logprobs), max(1 - sum exp(teacher_topk), eps)]
      p_S = [exp(student_topk_logprobs), max(1 - sum exp(student_topk), eps)]
    Supports `forward_kl` D_KL(p_T || p_S), `reverse_kl` D_KL(p_S || p_T), and `jsd` D_JSD^(beta)(p_T || p_S).
    """
    p_t = np.clip(np.exp(teacher_topk_logprobs), eps, 1.0)
    p_s = np.clip(np.exp(student_topk_logprobs), eps, 1.0)

    tail_t = np.clip(1.0 - np.sum(p_t, axis=-1, keepdims=True), eps, 1.0)
    tail_s = np.clip(1.0 - np.sum(p_s, axis=-1, keepdims=True), eps, 1.0)

    dist_t = np.concatenate([p_t, tail_t], axis=-1)
    dist_s = np.concatenate([p_s, tail_s], axis=-1)
    dist_t /= np.sum(dist_t, axis=-1, keepdims=True)
    dist_s /= np.sum(dist_s, axis=-1, keepdims=True)

    if mode == "forward_kl":
        return np.sum(dist_t * (np.log(dist_t) - np.log(dist_s)), axis=-1)
    if mode == "reverse_kl":
        return np.sum(dist_s * (np.log(dist_s) - np.log(dist_t)), axis=-1)
    if mode == "jsd":
        m = jsd_beta * dist_t + (1.0 - jsd_beta) * dist_s
        kl_tm = np.sum(dist_t * (np.log(dist_t) - np.log(m)), axis=-1)
        kl_sm = np.sum(dist_s * (np.log(dist_s) - np.log(m)), axis=-1)
        return jsd_beta * kl_tm + (1.0 - jsd_beta) * kl_sm
    raise ValueError(f"Unsupported mode: {mode}")
