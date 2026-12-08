import torch

from opd_lab.algorithms.losses import compute_clipped_policy_gradient_loss


def test_microbatch_gradient_accumulation_uses_rollout_global_weighted_token_count():
    current = torch.tensor(
        [[0.02, 0.04, 0.06], [0.08, 0.10, 0.12], [0.14, 0.16, 0.18]],
        requires_grad=True,
    )
    behavior = torch.zeros_like(current)
    advantages = torch.ones_like(current)
    mask = torch.tensor([[1, 1, 1], [1, 0, 0], [1, 1, 0]], dtype=torch.float32)
    weights = torch.tensor([[2.0], [1.0], [4.0]])
    global_denom = (mask * weights).sum()

    full_loss, _ = compute_clipped_policy_gradient_loss(
        current, behavior, advantages, mask, sample_weights=weights, global_denom=global_denom
    )
    full_loss.backward()
    expected_grad = current.grad.detach().clone()

    accumulated = current.detach().clone().requires_grad_(True)
    for start, end in ((0, 2), (2, 3)):
        loss, _ = compute_clipped_policy_gradient_loss(
            accumulated[start:end],
            behavior[start:end],
            advantages[start:end],
            mask[start:end],
            sample_weights=weights[start:end],
            global_denom=global_denom,
        )
        loss.backward()

    assert torch.allclose(accumulated.grad, expected_grad, atol=1e-7)


def test_global_denom_prevents_short_final_microbatch_from_getting_equal_batch_weight():
    current = torch.tensor([[0.1], [0.2], [0.3]], requires_grad=True)
    behavior = torch.zeros_like(current)
    advantages = torch.ones_like(current)
    mask = torch.ones_like(current)
    weights = torch.tensor([[3.0], [3.0], [1.0]])
    global_denom = (mask * weights).sum()

    first, _ = compute_clipped_policy_gradient_loss(
        current[:2], behavior[:2], advantages[:2], mask[:2], sample_weights=weights[:2], global_denom=global_denom
    )
    last, _ = compute_clipped_policy_gradient_loss(
        current[2:], behavior[2:], advantages[2:], mask[2:], sample_weights=weights[2:], global_denom=global_denom
    )
    assert not torch.isclose(first, last)
    assert torch.isclose(first + last, compute_clipped_policy_gradient_loss(
        current, behavior, advantages, mask, sample_weights=weights, global_denom=global_denom
    )[0])


def test_global_denom_preserves_subunit_domain_weights():
    current = torch.zeros((1, 1), requires_grad=True)
    loss, _ = compute_clipped_policy_gradient_loss(
        current,
        torch.zeros_like(current),
        torch.ones_like(current),
        torch.ones_like(current),
        sample_weights=torch.tensor([[0.1]]),
        global_denom=torch.tensor(0.1),
    )
    assert torch.isclose(loss, torch.tensor(-1.0))
