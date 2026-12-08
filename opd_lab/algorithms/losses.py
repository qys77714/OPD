from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

if TYPE_CHECKING:
    import torch


def _require_torch():
    try:
        import torch
        import torch.nn.functional as F

        return torch, F
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to run differentiable GPU training losses. "
            "Install server dependencies via `uv sync --extra train --extra eval --extra dev`."
        ) from exc


def gather_sampled_token_logprobs(
    logits: "torch.Tensor",
    target_ids: "torch.Tensor",
    temperature: float = 1.0,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    Memory-efficient extraction of per-token log-probabilities `log pi(y_t | x, y_<t)`
    and token-level Shannon entropy `H(pi(. | x, y_<t))` from causal LM logits.

    Args:
        logits: (B, L, V) next-token logits aligned with `target_ids` (already shifted).
        target_ids: (B, L) sampled token IDs.
        temperature: Softmax temperature.

    Returns:
        token_logprobs: (B, L) in float32
        token_entropy: (B, L) in float32
    """
    torch, F = _require_torch()
    scaled = logits.float() / max(temperature, 1e-5)
    log_probs = F.log_softmax(scaled, dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1)
    gathered = torch.gather(log_probs, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return gathered, entropy


def compute_off_policy_sft_loss(
    student_token_logprobs: "torch.Tensor",
    loss_mask: "torch.Tensor",
    sample_weights: Optional["torch.Tensor"] = None,
) -> Tuple["torch.Tensor", Dict[str, float]]:
    """
    Standard Off-Policy Distillation / SFT negative log-likelihood on teacher trajectories:
        L_SFT = - sum_{b,t} w_b * M_{b,t} * log pi_theta(y^*_{b,t} | x_b, y^*_{b,<t}) / sum M_{b,t}
    """
    torch, _ = _require_torch()
    mask = loss_mask.float()
    weights = sample_weights.float() if sample_weights is not None else torch.ones_like(mask)
    eff_mask = mask * weights
    denom = eff_mask.sum().clamp_min(1.0)
    nll = -(student_token_logprobs * eff_mask).sum() / denom
    return nll, {"loss/sft_nll": float(nll.detach().item())}


def compute_clipped_policy_gradient_loss(
    current_logprobs: "torch.Tensor",
    behavior_logprobs: "torch.Tensor",
    advantages: "torch.Tensor",
    loss_mask: "torch.Tensor",
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    sample_weights: Optional["torch.Tensor"] = None,
    ref_logprobs: Optional["torch.Tensor"] = None,
    kl_anchor_coef: float = 0.0,
    global_denom: Optional["torch.Tensor"] = None,
) -> Tuple["torch.Tensor", Dict[str, float]]:
    """
    Unified Clipped Surrogate Objective (PPO / GRPO / DAPO Clip-Higher) used across:
      - `grpo_rlvr` (Mix-RL & Single-Domain Teacher RL)
      - `opd_pg_reverse_kl` (Thinking Machines Lab Advantage-OPD)
      - `opd_hybrid_rlvr` (RLVR + OPD dense shaping)
      - `opsd` & `dapd` (Self-Distillation & Dual-Anchored Policy Distillation)
      - `mopd_naive`, `open_mopd`, `dn_mopd`, `ca_mopd` (Multi-Teacher OPD family)

    Note on Open-MOPD `student_reward_refresh`:
      When `student_reward_refresh=True` during inner mini-batch updates (`inner_ppo_epochs > 1`),
      the caller refreshes `advantages = sg(teacher_logprobs - current_logprobs.detach())` right
      before calling this function, eliminating multi-step reward staleness!
    """
    torch, _ = _require_torch()
    mask = loss_mask.float()
    weights = sample_weights.float() if sample_weights is not None else torch.ones_like(mask)
    eff_mask = mask * weights
    denom = (global_denom if global_denom is not None else eff_mask.sum()).clamp_min(1e-8)

    log_ratio = (current_logprobs - behavior_logprobs.detach()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)

    adv = advantages.detach()
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_obj = torch.minimum(surr1, surr2)
    pg_loss = -(pg_obj * eff_mask).sum() / denom

    total_loss = pg_loss
    metrics: Dict[str, float] = {
        "loss/pg": float(pg_loss.detach().item()),
        "policy/approx_kl_to_behavior": float(
            (((ratio - 1.0) - log_ratio) * mask).sum().detach().item() / mask.sum().clamp_min(1.0).item()
        ),
        "policy/clip_frac": float(
            ((torch.abs(ratio - clipped_ratio) > 1e-6).float() * mask).sum().detach().item()
            / mask.sum().clamp_min(1.0).item()
        ),
        "policy/mean_abs_adv": float(
            (adv.abs() * mask).sum().detach().item() / mask.sum().clamp_min(1.0).item()
        ),
    }

    if kl_anchor_coef > 0.0 and ref_logprobs is not None:
        # Schulman k3 unbiased non-negative KL estimator: exp(log_p_ref - log_p_cur) - (log_p_ref - log_p_cur) - 1
        diff = (ref_logprobs.detach() - current_logprobs).clamp(-15.0, 15.0)
        k3_kl = torch.exp(diff) - diff - 1.0
        kl_pen = (k3_kl * eff_mask).sum() / denom
        total_loss = total_loss + kl_anchor_coef * kl_pen
        metrics["loss/kl_anchor"] = float(kl_pen.detach().item())

    return total_loss, metrics


def compute_logit_distillation_loss(
    student_logits: "torch.Tensor",
    teacher_topk_logprobs: "torch.Tensor",
    teacher_topk_indices: "torch.Tensor",
    loss_mask: "torch.Tensor",
    mode: str = "reverse_kl",
    jsd_beta: float = 0.5,
    temperature: float = 1.0,
    sample_weights: Optional["torch.Tensor"] = None,
    global_denom: Optional["torch.Tensor"] = None,
) -> Tuple["torch.Tensor", Dict[str, float]]:
    """
    Direct Differentiable Token-Distribution OPD (`opd_logit_kl` / Qwen3 / GKD):
    Computes exact simplex-preserving Top-K + Tail-Bucket KL / JSD divergence at each
    on-policy state `s_t = (x, y_<t)` WITHOUT storing full (B, L, 151936) teacher tensors!

    Args:
        student_logits: (B, L, V) shifted causal logits from student.
        teacher_topk_logprobs: (B, L, K) teacher log-probabilities on teacher's top-K tokens.
        teacher_topk_indices: (B, L, K) vocabulary indices of teacher's top-K tokens.
        loss_mask: (B, L) active token mask (already multiplied by TIP mask if TIP is enabled).
        mode: 'reverse_kl' | 'forward_kl' | 'jsd'.
    """
    torch, F = _require_torch()
    eps = 1e-7
    mask = loss_mask.float()
    weights = sample_weights.float() if sample_weights is not None else torch.ones_like(mask)
    eff_mask = mask * weights
    denom = (global_denom if global_denom is not None else eff_mask.sum()).clamp_min(1e-8)

    s_topk_chunks = []
    inv_temp = 1.0 / max(temperature, 1e-5)
    seq_len = student_logits.shape[1]
    chunk_sz = 256
    for start in range(0, seq_len, chunk_sz):
        end = min(start + chunk_sz, seq_len)
        sub_log_probs = F.log_softmax(student_logits[:, start:end, :].float() * inv_temp, dim=-1)
        sub_tk = torch.gather(sub_log_probs, dim=-1, index=teacher_topk_indices[:, start:end, :])
        s_topk_chunks.append(sub_tk)
    s_topk_logprobs = torch.cat(s_topk_chunks, dim=1)

    p_t = teacher_topk_logprobs.float().exp().clamp(eps, 1.0)
    p_s = s_topk_logprobs.exp().clamp(eps, 1.0)

    tail_t = (1.0 - p_t.sum(dim=-1, keepdim=True)).clamp(eps, 1.0)
    tail_s = (1.0 - p_s.sum(dim=-1, keepdim=True)).clamp(eps, 1.0)

    dist_t = torch.cat([p_t, tail_t], dim=-1)
    dist_s = torch.cat([p_s, tail_s], dim=-1)
    dist_t = dist_t / dist_t.sum(dim=-1, keepdim=True)
    dist_s = dist_s / dist_s.sum(dim=-1, keepdim=True)

    log_t = torch.log(dist_t.clamp_min(eps))
    log_s = torch.log(dist_s.clamp_min(eps))

    if mode == "forward_kl":
        token_div = (dist_t * (log_t - log_s)).sum(dim=-1)
    elif mode == "reverse_kl":
        token_div = (dist_s * (log_s - log_t)).sum(dim=-1)
    elif mode == "jsd":
        m = (jsd_beta * dist_t + (1.0 - jsd_beta) * dist_s).clamp_min(eps)
        log_m = torch.log(m)
        kl_tm = (dist_t * (log_t - log_m)).sum(dim=-1)
        kl_sm = (dist_s * (log_s - log_m)).sum(dim=-1)
        token_div = jsd_beta * kl_tm + (1.0 - jsd_beta) * kl_sm
    else:
        raise ValueError(f"Unknown divergence mode: {mode}")

    loss = (token_div * eff_mask).sum() / denom
    return loss, {f"loss/logit_{mode}": float(loss.detach().item())}
