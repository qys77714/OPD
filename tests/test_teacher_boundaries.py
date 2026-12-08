from types import SimpleNamespace

import pytest
import torch

from opd_lab.config import ExperimentConfig, TeacherSpec
from opd_lab.data.schema import OPDExample
from opd_lab.models.rollout import RolloutBatch
from opd_lab.models.teacher_pool import MultiTeacherPool


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 99

    def __init__(self, prefill=True):
        self.prompt = [90, 91, 92, 93] + ([10, 11] if prefill else [94, 11])

    def apply_chat_template(self, messages, **kwargs):
        return self.prompt

    def encode(self, text, **kwargs):
        assert text == "<think>\n"
        return [10, 11]


def make_rollout():
    responses = torch.tensor([[10, 11, 12, 13], [12, 13, 0, 0], [10, 0, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]], dtype=torch.float32)
    return RolloutBatch(
        input_ids=torch.cat([torch.tensor([[90], [90], [90]]), responses], dim=1),
        attention_mask=torch.cat([torch.ones((3, 1), dtype=torch.long), mask.long()], dim=1),
        response_ids=responses,
        loss_mask=mask,
        behavior_logprobs=torch.full((3, 4), -2.0),
        prompt_lengths=[1, 1, 1],
        response_texts=["", "", ""],
        examples=[OPDExample(str(i), "math", "solve") for i in range(3)],
    )


def make_pool(tokenizer, max_prompt_length=1024):
    pool = MultiTeacherPool.__new__(MultiTeacherPool)
    pool.tokenizer = tokenizer
    pool.tokenizers = {"math": tokenizer}
    pool.max_prompt_length = max_prompt_length
    pool.specs = {"math": TeacherSpec("math", "unused", device="cpu")}
    pool.models = {"math": torch.nn.Linear(1, 1)}
    return pool


def capture_scores(monkeypatch):
    calls = []

    def forward(model, input_ids, attention_mask, response_len, **kwargs):
        calls.append((input_ids.clone(), attention_mask.clone()))
        targets = input_ids[:, -response_len:]
        return {
            "token_logprobs": targets.float(),
            "entropy": targets.float() + 100,
            "topk_logprobs": targets.float().unsqueeze(-1),
            "topk_indices": targets.unsqueeze(-1),
        }

    monkeypatch.setattr("opd_lab.models.teacher_pool.forward_response_logprobs_microbatched", forward)
    return calls


def test_overlap_removed_and_scores_reassembled_in_student_coordinates(monkeypatch):
    calls = capture_scores(monkeypatch)
    pool = make_pool(Tokenizer())
    rollout = make_rollout()
    original_ids = rollout.response_ids.clone()
    out = pool.score_rollouts_routed(rollout, topk=1)
    ids, attn = calls[0]
    # Full teacher system header survives although student prompt_lengths == 1.
    assert ids[0].tolist() == [90, 91, 92, 93, 10, 11, 12, 13, 0, 0]
    assert attn[0].tolist() == [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    assert out["score_mask"].tolist() == [[0, 0, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]]
    assert out["token_logprobs"][0].tolist() == [-2, -2, 12, 13]
    assert out["topk_indices"][0, :, 0].tolist() == [0, 0, 12, 13]
    assert out["entropy"][0].tolist() == [0, 0, 112, 113]
    # Already generated IDs and original rollout mask are immutable.
    assert torch.equal(rollout.response_ids, original_ids)
    assert rollout.loss_mask[0, :2].tolist() == [1, 1]


def test_teacher_prompt_uses_configured_length_cap(monkeypatch):
    calls = capture_scores(monkeypatch)
    pool = make_pool(Tokenizer(), max_prompt_length=4)
    pool.score_rollouts_routed(make_rollout())
    assert calls[0][0][0, :4].tolist() == [92, 93, 10, 11]


def test_shared_newline_is_not_treated_as_template_prefill(monkeypatch):
    calls = capture_scores(monkeypatch)
    pool = make_pool(Tokenizer(prefill=False))
    rollout = make_rollout()
    rollout.response_ids[0, 0] = 11
    out = pool.score_rollouts_routed(rollout)
    assert calls[0][0][0, 6:].tolist() == [11, 11, 12, 13]
    assert torch.equal(out["score_mask"], rollout.loss_mask)


@pytest.mark.parametrize("gamma", [0.0, 0.9])
def test_trainer_masks_boundary_advantages_on_initial_and_refreshed_epochs(monkeypatch, gamma):
    from opd_lab.trainer import OPDExperimentTrainer
    from opd_lab.algorithms.schedulers import DomainBudgetTracker
    import opd_lab.trainer as trainer_module

    rollout = make_rollout()
    trainer = OPDExperimentTrainer.__new__(OPDExperimentTrainer)
    trainer.cfg = ExperimentConfig()
    algo = trainer.cfg.algorithm
    algo.name = "opd_pg_reverse_kl"
    algo.student_reward_refresh = True
    algo.inner_ppo_epochs = 2
    algo.discount_gamma = gamma
    trainer.cfg.train.probe_disagreement_every = 0
    trainer.cfg.train.micro_batch_size = 2
    trainer.device = torch.device("cpu")
    trainer.ref_model = None
    trainer.student = torch.nn.Linear(4, 1, bias=False)
    trainer.optimizer = torch.optim.SGD(trainer.student.parameters(), lr=0.1)
    trainer.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lambda _: 1)
    trainer.sampler = SimpleNamespace(active_domains=["math"], update_domain_lengths=lambda _: None)
    trainer.budget_tracker = DomainBudgetTracker(
        domains=["math"], base_domain_weights={"math": 1},
        teacher_ref_scores={"math": 0.8}, base_ref_scores={"math": 0.5},
    )
    score_mask = rollout.loss_mask.clone()
    score_mask[0, :2] = 0
    score_mask[2] = 0
    trainer.teacher_pool = SimpleNamespace(score_rollouts_routed=lambda *a, **kw: {
        "token_logprobs": torch.ones_like(rollout.behavior_logprobs),
        "score_mask": score_mask,
    })
    seen = []

    def forward(model, input_ids, **kwargs):
        return {"token_logprobs": model.weight.expand(input_ids.shape[0], -1)}

    real_loss = trainer_module.compute_clipped_policy_gradient_loss

    def check_loss(**kwargs):
        seen.append((kwargs["advantages"].detach().clone(), kwargs["loss_mask"].clone()))
        return real_loss(**kwargs)

    monkeypatch.setattr(trainer_module, "forward_response_logprobs", forward)
    monkeypatch.setattr(trainer_module, "compute_clipped_policy_gradient_loss", check_loss)
    trainer._run_update_on_rollout(rollout, step_idx=1)
    assert len(seen) == 4
    for i in [0, 2]:
        adv, mask = seen[i]
        assert adv[0, :2].tolist() == [0, 0]
        assert mask[0, :2].tolist() == [0, 0]
    for i in [1, 3]:
        assert torch.count_nonzero(seen[i][0]) == 0
