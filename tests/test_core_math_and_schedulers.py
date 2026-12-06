from __future__ import annotations

import numpy as np

from opd_lab.algorithms.core_math import (
    apply_discount_returns_np,
    compute_dapd_token_advantages_np,
    compute_grpo_group_advantages_np,
    compute_opd_reverse_kl_advantages_np,
    compute_tip_importance_mask_np,
    compute_topk_tail_kl_np,
)
from opd_lab.algorithms.schedulers import DomainBudgetTracker
from opd_lab.diagnostics.probes import (
    compute_cross_teacher_disagreement_stats,
    compute_token_share_gini,
)


def test_discount_gamma_zero_vs_positive():
    rewards = np.array([[1.0, 2.0, 3.0, 99.0]])
    mask = np.array([[1.0, 1.0, 1.0, 0.0]])  # Last token masked padding

    g0 = apply_discount_returns_np(rewards, mask, gamma=0.0)
    np.testing.assert_allclose(g0, [[1.0, 2.0, 3.0, 0.0]])

    g_half = apply_discount_returns_np(rewards, mask, gamma=0.5)
    # t=2: 3.0; t=1: 2.0 + 0.5*3.0 = 3.5; t=0: 1.0 + 0.5*3.5 = 2.75
    np.testing.assert_allclose(g_half, [[2.75, 3.5, 3.0, 0.0]])


def test_grpo_group_advantages():
    rewards = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    adv = compute_grpo_group_advantages_np(rewards, group_size=4)
    # First group has mean 0.5, symmetric +/-; second group is flat -> all 0.0
    assert adv[0] > 0.9 and adv[2] < -0.9
    np.testing.assert_allclose(adv[4:], 0.0, atol=1e-7)


def test_dapd_clips_privilege_illusion_spikes():
    # Token 0 has an extreme +10 nat jump from privileged answer leakage; token 1 has normal +1 nat
    priv_lp = np.array([[-0.1, -1.0]])
    uncond_lp = np.array([[-10.1, -2.0]])
    stud_lp = np.array([[-10.1, -2.5]])
    mask = np.array([[1.0, 1.0]])

    opsd_adv = compute_opd_reverse_kl_advantages_np(priv_lp, stud_lp, mask, gamma=0.0)
    dapd_adv = compute_dapd_token_advantages_np(
        priv_lp, uncond_lp, stud_lp, mask, anchor_alpha=0.5, leakage_threshold=2.0
    )
    assert opsd_adv[0, 0] == 10.0  # Unbounded shortcut gradient in standard OPSD
    assert np.isclose(dapd_adv[0, 0], 1.0)  # Bounded by (1 - 0.5) * 2.0 = 1.0 in DAPD!
    assert dapd_adv[0, 1] > 0.9  # Valid reasoning step preserved


def test_tip_mask_selects_top_fraction():
    scores = np.array([[0.1, 0.9, 0.2, 0.8, 100.0]])
    mask = np.array([[1.0, 1.0, 1.0, 1.0, 0.0]])  # 4 active tokens
    tip = compute_tip_importance_mask_np(scores, mask, keep_ratio=0.5)
    np.testing.assert_allclose(tip, [[0.0, 1.0, 0.0, 1.0, 0.0]])


def test_topk_tail_divergences_non_negative_and_zero_when_equal():
    lp_a = np.log(np.array([[[0.5, 0.2, 0.1]]]))
    lp_b = np.log(np.array([[[0.2, 0.4, 0.1]]]))
    for mode in ("forward_kl", "reverse_kl", "jsd"):
        same = compute_topk_tail_kl_np(lp_a, lp_a, mode=mode)
        diff = compute_topk_tail_kl_np(lp_a, lp_b, mode=mode)
        assert np.allclose(same, 0.0, atol=1e-7)
        assert float(diff.item()) > 0.02


def test_open_mopd_token_share_balancing_equalizes_domain_mass():
    tracker = DomainBudgetTracker(domains=["math", "code", "if"])
    # Simulate 1 math sample (10 tokens), 1 code sample (10 tokens), 1 concise IF sample (2 tokens)
    domains = ["math", "code", "if"]
    mask = np.zeros((3, 10))
    mask[0, :10] = 1.0
    mask[1, :10] = 1.0
    mask[2, :2] = 1.0

    mult = tracker.compute_sample_multipliers(
        sample_domains=domains,
        loss_mask=mask,
        token_share_balancing=True,
    )
    weighted_mask = mask * mult
    dom_masses = [weighted_mask[i].sum() for i in range(3)]
    # All 3 domains now receive identical gradient token mass despite 5x sequence length disparity!
    np.testing.assert_allclose(dom_masses[0], dom_masses[1], rtol=1e-5)
    np.testing.assert_allclose(dom_masses[0], dom_masses[2], rtol=1e-5)


def test_disagreement_and_gini_probes():
    mask = np.array([[1, 1, 1, 0]])
    t_lps = {
        "math": np.array([[-1.0, -1.2, -0.5, -9.0]]),
        "if": np.array([[-1.1, -1.0, -0.6, -1.0]]),
    }
    stats = compute_cross_teacher_disagreement_stats(t_lps, mask)
    assert 0.10 < stats["probe/mean_teacher_disagreement_nats"] < 0.20
    assert stats["probe/frac_tokens_gt_1nat"] == 0.0

    assert np.isclose(compute_token_share_gini({"math": 1 / 3, "code": 1 / 3, "if": 1 / 3}), 0.0)
    assert compute_token_share_gini({"math": 0.48, "code": 0.48, "if": 0.04}) > 0.25
