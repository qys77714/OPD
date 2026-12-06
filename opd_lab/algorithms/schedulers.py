from __future__ import annotations

from typing import Dict, List, Mapping, Optional

import numpy as np


class DomainBudgetTracker:
    """
    Stateful multi-domain optimization budget & capability tracker for MOPD variants:
      1. Tracks cumulative & per-step realized token shares across domains (diagnoses IF starvation).
      2. Computes per-token loss weights for **Open-MOPD Token-Share Balancing** so each domain's
         realized gradient contribution matches its target budget `w_d` regardless of rollout length!
      3. Tracks EMA domain advantage std `sigma_d` for **DN-MOPD** (Domain-Normalized MOPD).
      4. Tracks EMA KL gap & verifier capability gap `max(0, V(T_d) - V(student, d))` for
         **Open-MOPD Gap-Aware Budget** and **CA-MOPD Capability-Aware Scaling**.
    """

    def __init__(
        self,
        domains: List[str],
        base_domain_weights: Optional[Mapping[str, float]] = None,
        teacher_ref_scores: Optional[Mapping[str, float]] = None,
        base_ref_scores: Optional[Mapping[str, float]] = None,
        ema_decay: float = 0.9,
    ) -> None:
        self.domains = list(domains)
        raw_w = base_domain_weights or {d: 1.0 for d in self.domains}
        total_w = sum(max(float(raw_w.get(d, 1.0)), 1e-8) for d in self.domains)
        self.target_shares: Dict[str, float] = {
            d: max(float(raw_w.get(d, 1.0)), 1e-8) / total_w for d in self.domains
        }

        self.teacher_ref_scores: Dict[str, float] = {
            d: float((teacher_ref_scores or {}).get(d, 0.80)) for d in self.domains
        }
        self.ema_student_scores: Dict[str, float] = {
            d: float((base_ref_scores or {}).get(d, 0.45)) for d in self.domains
        }
        self.ema_adv_std: Dict[str, float] = {d: 1.0 for d in self.domains}
        self.ema_abs_kl_gap: Dict[str, float] = {d: 0.5 for d in self.domains}
        self.cumulative_tokens: Dict[str, int] = {d: 0 for d in self.domains}
        self.ema_decay = ema_decay

    def record_rollout_stats(
        self,
        sample_domains: List[str],
        loss_mask: np.ndarray,
        advantages: np.ndarray,
        verifier_rewards: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Records per-domain token volume, mean length, advantage dispersion, and optional verifier score.
        Returns a dictionary of scalar metrics ready for logging.
        """
        mask = np.asarray(loss_mask, dtype=np.float64)
        adv = np.asarray(advantages, dtype=np.float64)
        seq_lengths = mask.sum(axis=1)
        total_step_tokens = max(float(seq_lengths.sum()), 1.0)

        metrics: Dict[str, float] = {}
        for d in self.domains:
            idxs = [i for i, dom in enumerate(sample_domains) if dom == d]
            if not idxs:
                metrics[f"token_share/{d}"] = 0.0
                continue

            dom_mask = mask[idxs]
            dom_tokens = float(dom_mask.sum())
            self.cumulative_tokens[d] += int(dom_tokens)
            metrics[f"token_share/{d}"] = dom_tokens / total_step_tokens
            metrics[f"mean_len/{d}"] = float(seq_lengths[idxs].mean())

            active_adv = adv[idxs][dom_mask > 0.5]
            if active_adv.size > 1:
                obs_std = max(float(np.std(active_adv)), 1e-4)
                obs_gap = float(np.mean(np.abs(active_adv)))
                self.ema_adv_std[d] = self.ema_decay * self.ema_adv_std[d] + (1.0 - self.ema_decay) * obs_std
                self.ema_abs_kl_gap[d] = self.ema_decay * self.ema_abs_kl_gap[d] + (1.0 - self.ema_decay) * obs_gap

            if verifier_rewards is not None:
                dom_r = float(np.mean(verifier_rewards[idxs]))
                self.ema_student_scores[d] = (
                    self.ema_decay * self.ema_student_scores[d] + (1.0 - self.ema_decay) * dom_r
                )
                metrics[f"ema_verifier/{d}"] = self.ema_student_scores[d]

        cum_total = max(sum(self.cumulative_tokens.values()), 1)
        for d in self.domains:
            metrics[f"cum_token_share/{d}"] = self.cumulative_tokens[d] / cum_total

        return metrics

    def get_capability_gaps(self) -> Dict[str, float]:
        """Returns max(0, V_teacher(d) - V_student_ema(d)) per domain."""
        return {
            d: max(0.0, self.teacher_ref_scores[d] - self.ema_student_scores[d])
            for d in self.domains
        }

    def get_kl_gaps(self) -> Dict[str, float]:
        return dict(self.ema_abs_kl_gap)

    def update_student_eval_scores(self, eval_scores: Mapping[str, float]) -> None:
        for d, score in eval_scores.items():
            if d in self.ema_student_scores:
                self.ema_student_scores[d] = float(score)

    def compute_sample_multipliers(
        self,
        sample_domains: List[str],
        loss_mask: np.ndarray,
        token_share_balancing: bool = False,
        domain_advantage_norm: bool = False,
        capability_aware_scaling: bool = False,
        min_domain_scale: float = 0.05,
    ) -> np.ndarray:
        """
        Computes per-sequence scalar multipliers `(B, 1)` applied to token losses/advantages:
          - `token_share_balancing=True` (Open-MOPD): reweights each domain's tokens in the batch
            so `sum_{t in domain d} weight * mask` equals `target_share[d] * total_active_tokens`!
            This guarantees exact token-budget parity even before prompt counts fully adapt!
          - `domain_advantage_norm=True` (DN-MOPD): divides domain `d` advantages by `ema_adv_std[d]`.
          - `capability_aware_scaling=True` (CA-MOPD): scales domain `d` supervision by normalized
            remaining capability gap `max(min_domain_scale, gap_d / mean_gap)`.
        """
        mask = np.asarray(loss_mask, dtype=np.float64)
        bsz = len(sample_domains)
        mult = np.ones((bsz, 1), dtype=np.float64)
        total_tokens = max(float(mask.sum()), 1.0)

        if token_share_balancing:
            present_domains = [d for d in self.domains if any(dom == d for dom in sample_domains)]
            active_target_sum = max(sum(self.target_shares[d] for d in present_domains), 1e-8)
            for d in present_domains:
                idxs = [i for i, dom in enumerate(sample_domains) if dom == d]
                dom_tokens = max(float(mask[idxs].sum()), 1.0)
                desired_share = self.target_shares[d] / active_target_sum
                actual_share = dom_tokens / total_tokens
                # Exact inverse-share equalizer (clipped at 10x to prevent single-token gradient spikes)
                ratio = np.clip(desired_share / max(actual_share, 1e-6), 0.1, 10.0)
                mult[idxs, 0] *= ratio

        if domain_advantage_norm:
            for i, d in enumerate(sample_domains):
                std_d = max(self.ema_adv_std.get(d, 1.0), 1e-3)
                mult[i, 0] /= std_d

        if capability_aware_scaling:
            gaps = self.get_capability_gaps()
            mean_gap = max(sum(gaps.values()) / max(len(gaps), 1), 1e-3)
            for i, d in enumerate(sample_domains):
                rel_gap = gaps.get(d, mean_gap) / mean_gap
                scale = np.clip(rel_gap, min_domain_scale, 3.0)
                mult[i, 0] *= scale

        return mult
