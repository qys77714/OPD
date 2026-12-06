from __future__ import annotations

import random
from typing import Dict, List, Optional

import numpy as np

from opd_lab.data.schema import OPDExample


class DomainAwareBatchSampler:
    """
    Samples prompt batches across multiple domains ('math', 'code', 'if', ...).

    Supports:
    1. Vanilla MOPD / Mix-RL: samples prompts proportional to static `base_weights`
       (e.g., 1:1:1 prompt ratio, which causes long-CoT math/code to consume >90% of gradient tokens!).
    2. Open-MOPD Token-Share Balancing: scales prompt sampling probabilities inversely by each domain's
       EMA response length L_d so that *expected active tokens per step* match target domain shares:
           p_prompt(d) ∝ target_token_share(d) / max(EMA_length(d), min_len)
    3. Gap-Aware Dynamic Budget (Open-MOPD / CA-MOPD): updates `target_token_share(d)` dynamically
       according to remaining capability/KL gap Δ_d^τ.
    """

    def __init__(
        self,
        examples: List[OPDExample],
        domains: List[str],
        base_weights: Optional[Dict[str, float]] = None,
        token_share_balancing: bool = False,
        ema_decay: float = 0.9,
        seed: int = 42,
    ) -> None:
        self.domains = list(domains)
        self.pools: Dict[str, List[OPDExample]] = {d: [] for d in self.domains}
        for ex in examples:
            if ex.domain in self.pools:
                self.pools[ex.domain].append(ex)

        self.active_domains = [d for d in self.domains if len(self.pools[d]) > 0]
        if not self.active_domains:
            raise ValueError(
                f"No examples matched requested domains {self.domains}. "
                f"Available domains in file: {sorted({e.domain for e in examples})}"
            )

        raw_w = base_weights or {d: 1.0 for d in self.active_domains}
        total_w = sum(max(raw_w.get(d, 1.0), 1e-8) for d in self.active_domains)
        self.base_shares: Dict[str, float] = {
            d: max(raw_w.get(d, 1.0), 1e-8) / total_w for d in self.active_domains
        }
        self.dynamic_target_shares: Dict[str, float] = dict(self.base_shares)
        self.token_share_balancing = token_share_balancing
        self.ema_decay = ema_decay

        # Initialize EMA token lengths equally; updates online from actual student rollouts
        self.ema_response_len: Dict[str, float] = {d: 512.0 for d in self.active_domains}
        self._cursors: Dict[str, int] = {d: 0 for d in self.active_domains}
        self._rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)

        for d in self.active_domains:
            self._rng.shuffle(self.pools[d])

    def update_domain_lengths(self, observed_mean_lengths: Dict[str, float]) -> None:
        """Update EMA of generated token length per domain after each rollout step."""
        for d, length in observed_mean_lengths.items():
            if d in self.ema_response_len and length > 0:
                old = self.ema_response_len[d]
                self.ema_response_len[d] = self.ema_decay * old + (1.0 - self.ema_decay) * float(length)

    def update_target_shares_from_gaps(
        self,
        domain_gaps: Dict[str, float],
        temperature: float = 1.0,
        min_share: float = 0.08,
    ) -> Dict[str, float]:
        """
        Open-MOPD Gap-Aware Dynamic Budget Allocation:
            target_share(d) ∝ base_share(d) * max(gap(d), eps)^(1 / temperature)
        with a floor `min_share` so mastered domains never suffer catastrophic forgetting.
        """
        eps = 1e-3
        temp = max(temperature, 1e-3)
        unnorm: Dict[str, float] = {}
        for d in self.active_domains:
            gap = max(float(domain_gaps.get(d, 0.1)), eps)
            unnorm[d] = self.base_shares[d] * (gap ** (1.0 / temp))

        total = sum(unnorm.values())
        k = len(self.active_domains)
        eff_min = min(min_share, 1.0 / max(k, 1) * 0.8)
        residual = 1.0 - k * eff_min
        for d in self.active_domains:
            self.dynamic_target_shares[d] = eff_min + residual * (unnorm[d] / max(total, 1e-12))
        return dict(self.dynamic_target_shares)

    def current_prompt_probabilities(self) -> Dict[str, float]:
        """
        Compute prompt sampling probabilities across domains.
        If `token_share_balancing=True`, divides target token share by EMA sequence length
        (capped at 8x max ratio to avoid extreme single-example oversampling).
        """
        scores: Dict[str, float] = {}
        min_len = min(self.ema_response_len.values())
        for d in self.active_domains:
            target = self.dynamic_target_shares[d]
            if self.token_share_balancing:
                # Cap relative length ratio at 12x for variance stability
                rel_len = min(max(self.ema_response_len[d] / max(min_len, 16.0), 1.0), 12.0)
                scores[d] = target / rel_len
            else:
                scores[d] = target
        total = sum(scores.values())
        return {d: scores[d] / max(total, 1e-12) for d in self.active_domains}

    def _next_from_domain(self, domain: str) -> OPDExample:
        pool = self.pools[domain]
        idx = self._cursors[domain]
        if idx >= len(pool):
            self._rng.shuffle(pool)
            idx = 0
        ex = pool[idx]
        self._cursors[domain] = idx + 1
        return ex

    def sample_batch(self, batch_size: int) -> List[OPDExample]:
        probs = self.current_prompt_probabilities()
        p_vec = np.array([probs[d] for d in self.active_domains], dtype=np.float64)
        p_vec /= p_vec.sum()

        # Low-variance stratified / stochastic rounding allocation
        exact_counts = p_vec * batch_size
        counts = np.floor(exact_counts).astype(int)
        rem = batch_size - int(counts.sum())
        if rem > 0:
            frac = exact_counts - counts
            if frac.sum() > 0:
                frac /= frac.sum()
                extra_idx = self._np_rng.choice(len(self.active_domains), size=rem, replace=False, p=frac)
                for idx in extra_idx:
                    counts[idx] += 1
            else:
                counts[0] += rem

        batch: List[OPDExample] = []
        for d, c in zip(self.active_domains, counts):
            for _ in range(int(c)):
                batch.append(self._next_from_domain(d))
        self._rng.shuffle(batch)
        return batch
