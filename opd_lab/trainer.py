from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from opd_lab.algorithms.core_math import (
    compute_dapd_token_advantages_np,
    compute_grpo_group_advantages_np,
    compute_opd_reverse_kl_advantages_np,
    compute_tip_importance_mask_np,
)
from opd_lab.algorithms.losses import (
    compute_clipped_policy_gradient_loss,
    compute_off_policy_sft_loss,
)
from opd_lab.algorithms.schedulers import DomainBudgetTracker
from opd_lab.config import ExperimentConfig, resolve_model_path
from opd_lab.data.sampler import DomainAwareBatchSampler
from opd_lab.data.schema import OPDExample, load_jsonl
from opd_lab.diagnostics.probes import (
    compute_cross_teacher_disagreement_stats,
    compute_staleness_drift_stats,
    compute_token_share_gini,
)
from opd_lab.models.rollout import (
    RolloutBatch,
    apply_qwen_chat_template,
    forward_chunked_logit_distillation_loss,
    forward_response_logprobs,
    forward_response_logprobs_microbatched,
    generate_on_policy_rollouts,
)
from opd_lab.models.teacher_pool import MultiTeacherPool
from opd_lab.verifiers.composite import (
    compute_capability_integration_metrics,
    verify_example_response,
)


class OPDExperimentTrainer:
    """
    Unified Trainer for controlled apples-to-apples comparison of:
      - Baselines: `off_policy_sft`, `grpo_rlvr` (Single-Domain Specialist RL & Mix-RL)
      - Single-Teacher OPD: `opd_pg_reverse_kl`, `opd_logit_kl` (FKL/RKL/GKD-JSD/Top-K/TIP), `opd_hybrid_rlvr`
      - Self-Distillation: `opsd`, `dapd` (Dual-Anchored Policy Distillation)
      - Multi-Teacher OPD: `mopd_naive`, `open_mopd`, `dn_mopd`, `ca_mopd`
    """

    def __init__(self, cfg: ExperimentConfig) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

        self.cfg = cfg
        self.cfg.validate()
        self.out_dir = Path(cfg.train.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with (self.out_dir / "resolved_config.json").open("w", encoding="utf-8") as f:
            json.dump(self.cfg.to_dict(), f, indent=2, ensure_ascii=False)

        torch.manual_seed(cfg.train.seed)
        np.random.seed(cfg.train.seed)

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        self.torch_dtype = dtype_map.get(cfg.model.dtype, torch.bfloat16)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        student_path = resolve_model_path(cfg.model.student_model_name_or_path)
        tok_path = resolve_model_path(
            cfg.model.tokenizer_name_or_path or cfg.model.student_model_name_or_path
        )
        self.tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        try:
            self.student = AutoModelForCausalLM.from_pretrained(
                student_path,
                dtype=self.torch_dtype,
                attn_implementation=cfg.model.attn_implementation,
            )
        except TypeError:
            self.student = AutoModelForCausalLM.from_pretrained(
                student_path,
                torch_dtype=self.torch_dtype,
                attn_implementation=cfg.model.attn_implementation,
            )
        if cfg.model.gradient_checkpointing:
            self.student.gradient_checkpointing_enable()
            if hasattr(self.student, "enable_input_require_grads"):
                self.student.enable_input_require_grads()

        if cfg.model.use_lora:
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=cfg.model.lora_r,
                lora_alpha=cfg.model.lora_alpha,
                target_modules=cfg.model.lora_target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            self.student = get_peft_model(self.student, lora_cfg)

        self.student.to(self.device)
        self.student.train()

        # Frozen reference model needed only for OPSD, DAPD, or explicit KL anchoring
        self.needs_ref = cfg.algorithm.name in ("opsd", "dapd") or cfg.algorithm.kl_anchor_coef > 0.0
        self.ref_model = None
        if self.needs_ref:
            self.ref_model = copy.deepcopy(self.student).eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

        # Load Teacher Pool (empty for pure SFT / GRPO / OPSD / DAPD unless configured)
        self.teacher_pool: Optional[MultiTeacherPool] = None
        if cfg.model.teachers:
            self.teacher_pool = MultiTeacherPool(
                teacher_specs=cfg.model.teachers,
                tokenizer=self.tokenizer,
                dtype_str=cfg.model.dtype,
                attn_implementation=cfg.model.attn_implementation,
                fallback_ref_model=self.ref_model,
                max_prompt_length=cfg.data.max_prompt_length,
            )
        elif cfg.algorithm.name in ("opsd", "dapd"):
            self.teacher_pool = MultiTeacherPool(
                teacher_specs={},
                tokenizer=self.tokenizer,
                dtype_str=cfg.model.dtype,
                attn_implementation=cfg.model.attn_implementation,
                fallback_ref_model=self.ref_model,
                max_prompt_length=cfg.data.max_prompt_length,
            )

        # Optimizer & Scheduler
        trainable_params = [p for p in self.student.parameters() if p.requires_grad]
        if cfg.train.optimizer_type == "adamw_8bit":
            import bitsandbytes as bnb  # type: ignore

            self.optimizer = bnb.optim.AdamW8bit(
                trainable_params,
                lr=cfg.train.learning_rate,
                weight_decay=cfg.train.weight_decay,
            )
        else:
            self.optimizer = torch.optim.AdamW(
                trainable_params,
                lr=cfg.train.learning_rate,
                weight_decay=cfg.train.weight_decay,
            )
        self.lr_scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=cfg.train.warmup_steps,
            num_training_steps=max(cfg.train.total_steps * max(cfg.algorithm.inner_ppo_epochs, 1), 1),
        )

        # Datasets, Domain Sampler, & Budget Tracker
        self.train_examples = load_jsonl(cfg.data.train_path, domains=cfg.data.domains)
        self.eval_examples = (
            load_jsonl(cfg.data.eval_path, domains=cfg.data.domains)
            if Path(cfg.data.eval_path).exists()
            else []
        )
        if cfg.data.max_eval_samples is not None and len(self.eval_examples) > cfg.data.max_eval_samples:
            # Keep balanced slice across domains
            step_stride = max(len(self.eval_examples) // cfg.data.max_eval_samples, 1)
            self.eval_examples = self.eval_examples[::step_stride][: cfg.data.max_eval_samples]

        # Auto-enable canonical recipe flags when named preset is chosen
        algo = self.cfg.algorithm
        if algo.name == "open_mopd":
            # Default Open-MOPD enables all 3 fixes unless explicitly overridden to False by user
            pass
        elif algo.name == "dn_mopd":
            algo.domain_advantage_norm = True
        elif algo.name == "ca_mopd":
            algo.capability_aware_scaling = True

        self.sampler = DomainAwareBatchSampler(
            examples=self.train_examples,
            domains=cfg.data.domains,
            base_weights=cfg.data.domain_weights,
            token_share_balancing=algo.token_share_balancing,
            seed=cfg.train.seed,
        )
        self.budget_tracker = DomainBudgetTracker(
            domains=self.sampler.active_domains,
            base_domain_weights=cfg.data.domain_weights,
            teacher_ref_scores=algo.teacher_reference_scores,
            base_ref_scores=algo.base_reference_scores,
        )

        self.metrics_log_path = self.out_dir / "metrics.jsonl"
        self.eval_log_path = self.out_dir / "eval_history.jsonl"

        if cfg.train.use_wandb:
            import wandb

            wandb.init(
                project=cfg.train.wandb_project,
                name=cfg.train.experiment_name,
                config=cfg.to_dict(),
            )

    def _build_off_policy_sft_batch(self, prompts: List[OPDExample]) -> RolloutBatch:
        """Builds a static RolloutBatch directly from `example.teacher_response` (or `privileged_hint`)."""
        import torch

        pad_id = self.tokenizer.pad_token_id
        eos_id = self.tokenizer.eos_token_id
        p_lists: List[List[int]] = []
        r_lists: List[List[int]] = []

        for ex in prompts:
            p_ids = apply_qwen_chat_template(
                self.tokenizer,
                ex.build_student_messages(),
                enable_thinking=self.cfg.model.enable_thinking,
                add_generation_prompt=True,
            )[-self.cfg.data.max_prompt_length :]
            target_text = ex.teacher_response or ex.privileged_hint or ex.ground_truth
            r_ids = self.tokenizer.encode(target_text, add_special_tokens=False)
            if eos_id is not None:
                r_ids = r_ids + [eos_id]
            r_ids = r_ids[: self.cfg.data.max_new_tokens]
            p_lists.append(p_ids)
            r_lists.append(r_ids)

        bsz = len(prompts)
        p_pad = max(len(p) for p in p_lists)
        r_len = max(max(len(r) for r in r_lists), 1)

        p_tensor = torch.full((bsz, p_pad), pad_id, dtype=torch.long, device=self.device)
        p_attn = torch.zeros((bsz, p_pad), dtype=torch.long, device=self.device)
        r_tensor = torch.full((bsz, r_len), pad_id, dtype=torch.long, device=self.device)
        loss_mask = torch.zeros((bsz, r_len), dtype=torch.float32, device=self.device)
        p_lens: List[int] = []

        for i, (p_ids, r_ids) in enumerate(zip(p_lists, r_lists)):
            p_lens.append(len(p_ids))
            p_tensor[i, p_pad - len(p_ids) :] = torch.tensor(p_ids, dtype=torch.long, device=self.device)
            p_attn[i, p_pad - len(p_ids) :] = 1
            r_tensor[i, : len(r_ids)] = torch.tensor(r_ids, dtype=torch.long, device=self.device)
            loss_mask[i, : len(r_ids)] = 1.0

        full_ids = torch.cat([p_tensor, r_tensor], dim=1)
        full_attn = torch.cat([p_attn, loss_mask.long()], dim=1)
        zeros_lp = torch.zeros_like(loss_mask)

        return RolloutBatch(
            input_ids=full_ids,
            attention_mask=full_attn,
            response_ids=r_tensor,
            loss_mask=loss_mask,
            behavior_logprobs=zeros_lp,
            prompt_lengths=p_lens,
            response_texts=[ex.teacher_response or ex.privileged_hint for ex in prompts],
            examples=prompts,
        )

    def _run_update_on_rollout(
        self,
        rollout: RolloutBatch,
        step_idx: int,
    ) -> Dict[str, float]:
        import torch

        algo = self.cfg.algorithm
        bsz, r_len = rollout.response_ids.shape
        mask_np = rollout.loss_mask.detach().cpu().numpy()
        beh_lp_np = rollout.behavior_logprobs.detach().cpu().numpy()
        sample_domains = [ex.domain for ex in rollout.examples]

        step_metrics: Dict[str, float] = {}

        # --- Case 1: Off-Policy SFT ---
        if algo.name == "off_policy_sft":
            self.optimizer.zero_grad(set_to_none=True)
            mb = max(self.cfg.train.micro_batch_size, 1)
            n_chunks = math.ceil(bsz / mb)
            total_sft_loss = 0.0
            for start in range(0, bsz, mb):
                end = min(start + mb, bsz)
                fwd = forward_response_logprobs(
                    self.student,
                    input_ids=rollout.input_ids[start:end],
                    attention_mask=rollout.attention_mask[start:end],
                    response_len=r_len,
                )
                loss, _ = compute_off_policy_sft_loss(
                    student_token_logprobs=fwd["token_logprobs"],
                    loss_mask=rollout.loss_mask[start:end],
                )
                (loss / n_chunks).backward()
                total_sft_loss += float(loss.detach().item()) / n_chunks

            torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.cfg.train.max_grad_norm)
            self.optimizer.step()
            self.lr_scheduler.step()
            step_metrics["loss/sft_nll"] = total_sft_loss
            return step_metrics

        # --- Compute Verifier Rewards when needed (GRPO, Hybrid, CA-MOPD, or MOPD tracking) ---
        verifier_rewards: Optional[np.ndarray] = None
        if algo.name in ("grpo_rlvr", "opd_hybrid_rlvr", "ca_mopd", "open_mopd", "mopd_naive", "dn_mopd"):
            verifier_rewards = np.array(
                [
                    verify_example_response(ex, resp_txt)
                    for ex, resp_txt in zip(rollout.examples, rollout.response_texts)
                ],
                dtype=np.float64,
            )
            step_metrics["verifier/batch_mean_reward"] = float(np.mean(verifier_rewards))
            for dom in self.sampler.active_domains:
                dom_idx = [i for i, d in enumerate(sample_domains) if d == dom]
                if dom_idx:
                    step_metrics[f"verifier/acc_{dom}"] = float(np.mean(verifier_rewards[dom_idx]))

        # --- Compute Teacher / Self-Teacher Scoring when needed ---
        teacher_lp_tensor: Optional[torch.Tensor] = None
        teacher_topk_lp: Optional[torch.Tensor] = None
        teacher_topk_idx: Optional[torch.Tensor] = None
        uncond_anchor_lp_np: Optional[np.ndarray] = None

        if algo.name in (
            "opd_pg_reverse_kl",
            "opd_logit_kl",
            "opd_hybrid_rlvr",
            "mopd_naive",
            "open_mopd",
            "dn_mopd",
            "ca_mopd",
        ):
            if self.teacher_pool is None:
                raise RuntimeError(f"Algorithm '{algo.name}' requires `model.teachers` to be configured.")
            want_topk = algo.topk_logits if algo.name == "opd_logit_kl" else None
            t_out = self.teacher_pool.score_rollouts_routed(rollout, topk=want_topk)
            teacher_lp_tensor = t_out["token_logprobs"]
            teacher_topk_lp = t_out.get("topk_logprobs")
            teacher_topk_idx = t_out.get("topk_indices")
            # Template-prefilled response tokens have no teacher target. Exclude
            # them both initially and in refreshed advantages/global token counts.
            mask_np = mask_np * t_out["score_mask"].detach().cpu().numpy()

            # Optional Open-MOPD Cross-Teacher Disagreement Probe
            if (
                self.cfg.train.probe_disagreement_every > 0
                and step_idx % self.cfg.train.probe_disagreement_every == 0
                and len(self.cfg.model.teachers) >= 2
            ):
                probe_dict = self.teacher_pool.score_all_teachers_for_disagreement_probe(rollout)
                if len(probe_dict) >= 2:
                    probe_np = {k: v.detach().cpu().numpy() for k, v in probe_dict.items()}
                    probe_n = next(iter(probe_np.values())).shape[0]
                    step_metrics.update(compute_cross_teacher_disagreement_stats(probe_np, mask_np[:probe_n]))

        elif algo.name in ("opsd", "dapd"):
            assert self.teacher_pool is not None and self.ref_model is not None
            priv_out = self.teacher_pool.score_privileged_self_teacher(
                self.ref_model,
                rollout,
                enable_thinking=self.cfg.model.enable_thinking,
            )
            teacher_lp_tensor = priv_out["token_logprobs"]
            if algo.name == "dapd":
                uncond_out = forward_response_logprobs_microbatched(
                    self.ref_model,
                    input_ids=rollout.input_ids,
                    attention_mask=rollout.attention_mask,
                    response_len=r_len,
                    micro_batch_size=max(self.cfg.train.micro_batch_size, 1),
                    temperature=self.cfg.train.temperature,
                )
                uncond_anchor_lp_np = uncond_out["token_logprobs"].detach().cpu().numpy()

        ref_lp_tensor: Optional[torch.Tensor] = None
        if algo.kl_anchor_coef > 0.0 and self.ref_model is not None:
            ref_out = forward_response_logprobs_microbatched(
                self.ref_model,
                input_ids=rollout.input_ids,
                attention_mask=rollout.attention_mask,
                response_len=r_len,
                micro_batch_size=max(self.cfg.train.micro_batch_size, 1),
            )
            ref_lp_tensor = ref_out["token_logprobs"].detach()

        # --- Build Initial Token Advantages (NumPy) ---
        teacher_lp_np = (
            teacher_lp_tensor.detach().cpu().numpy()
            if teacher_lp_tensor is not None
            else np.zeros_like(beh_lp_np)
        )

        if algo.name == "grpo_rlvr":
            assert verifier_rewards is not None
            seq_adv = compute_grpo_group_advantages_np(
                verifier_rewards, group_size=max(self.cfg.data.group_size, 1)
            )
            adv_np = seq_adv[:, None] * mask_np
        elif algo.name == "opd_hybrid_rlvr":
            assert verifier_rewards is not None
            seq_adv = compute_grpo_group_advantages_np(
                verifier_rewards, group_size=max(self.cfg.data.group_size, 1)
            )
            opd_adv = compute_opd_reverse_kl_advantages_np(
                teacher_lp_np, beh_lp_np, mask_np, gamma=algo.discount_gamma
            )
            adv_np = (algo.rlvr_weight * seq_adv[:, None] + algo.opd_weight * opd_adv) * mask_np
        elif algo.name == "dapd":
            assert uncond_anchor_lp_np is not None
            adv_np = compute_dapd_token_advantages_np(
                priv_teacher_logprobs=teacher_lp_np,
                uncond_anchor_logprobs=uncond_anchor_lp_np,
                student_logprobs=beh_lp_np,
                loss_mask=mask_np,
                anchor_alpha=algo.dapd_anchor_alpha,
                leakage_threshold=algo.dapd_leakage_threshold,
            )
        else:
            adv_np = compute_opd_reverse_kl_advantages_np(
                teacher_lp_np, beh_lp_np, mask_np, gamma=algo.discount_gamma
            )

        adv_np = np.clip(adv_np, -algo.token_advantage_clip, algo.token_advantage_clip)

        # --- Apply TIP (Token-Importance-Aware OPD) Mask if configured ---
        active_mask_np = compute_tip_importance_mask_np(
            importance_scores=np.abs(teacher_lp_np - beh_lp_np),
            loss_mask=mask_np,
            keep_ratio=algo.tip_keep_ratio,
        )
        active_mask_tensor = torch.tensor(active_mask_np, dtype=torch.float32, device=self.device)

        # --- Record Multi-Domain Budget Diagnostics & Update Adaptive Samplers ---
        budget_stats = self.budget_tracker.record_rollout_stats(
            sample_domains=sample_domains,
            loss_mask=mask_np,
            advantages=adv_np,
            verifier_rewards=verifier_rewards,
        )
        step_metrics.update(budget_stats)
        token_shares_now = {
            d: budget_stats.get(f"token_share/{d}", 0.0) for d in self.sampler.active_domains
        }
        step_metrics["probe/token_share_gini"] = compute_token_share_gini(token_shares_now)

        mean_lens_now = {
            d: budget_stats[f"mean_len/{d}"]
            for d in self.sampler.active_domains
            if f"mean_len/{d}" in budget_stats
        }
        self.sampler.update_domain_lengths(mean_lens_now)

        if algo.gap_aware_budget:
            # Combine verifier capability gap (if available) or KL gap
            gaps = (
                self.budget_tracker.get_capability_gaps()
                if verifier_rewards is not None
                else self.budget_tracker.get_kl_gaps()
            )
            new_targets = self.sampler.update_target_shares_from_gaps(
                gaps, temperature=algo.gap_temperature
            )
            self.budget_tracker.target_shares = dict(new_targets)
            for d, sh in new_targets.items():
                step_metrics[f"target_budget/{d}"] = sh

        # Compute per-sample domain multipliers (Open-MOPD Token-Share, DN-MOPD, CA-MOPD)
        mult_np = self.budget_tracker.compute_sample_multipliers(
            sample_domains=sample_domains,
            loss_mask=active_mask_np,
            token_share_balancing=algo.token_share_balancing,
            domain_advantage_norm=algo.domain_advantage_norm,
            capability_aware_scaling=algo.capability_aware_scaling,
            min_domain_scale=algo.min_domain_scale,
        )
        mult_np = np.clip(mult_np, 0.0, algo.max_sample_weight)
        sample_weights = torch.tensor(mult_np, dtype=torch.float32, device=self.device)
        advantages_tensor = torch.tensor(adv_np, dtype=torch.float32, device=self.device)
        global_denom = (
            active_mask_tensor * sample_weights.view(-1, 1)
        ).sum().detach().clamp_min(1e-8)

        # --- Inner Optimization Loop (supports multi-epoch reuse & Open-MOPD Reward Refresh) ---
        mb = max(self.cfg.train.micro_batch_size, 1)
        inner_epochs = max(algo.inner_ppo_epochs, 1)

        last_loss_metrics: Dict[str, float] = {}
        for inner_ep in range(inner_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            epoch_loss_sums: Dict[str, float] = {}
            epoch_policy_sums: Dict[str, float] = {}
            epoch_active_tokens = 0.0
            for start in range(0, bsz, mb):
                end = min(start + mb, bsz)
                if algo.name == "opd_logit_kl":
                    assert teacher_topk_lp is not None and teacher_topk_idx is not None
                    cur_lp = rollout.behavior_logprobs[start:end]
                    loss, l_metrics = forward_chunked_logit_distillation_loss(
                        model=self.student,
                        input_ids=rollout.input_ids[start:end],
                        attention_mask=rollout.attention_mask[start:end],
                        response_len=r_len,
                        teacher_topk_logprobs=teacher_topk_lp[start:end],
                        teacher_topk_indices=teacher_topk_idx[start:end],
                        loss_mask=active_mask_tensor[start:end],
                        mode=algo.divergence_mode,
                        jsd_beta=algo.jsd_beta,
                        temperature=algo.distill_temperature,
                        sample_weights=sample_weights[start:end],
                        global_denom=global_denom,
                    )
                else:
                    fwd = forward_response_logprobs(
                        self.student,
                        input_ids=rollout.input_ids[start:end],
                        attention_mask=rollout.attention_mask[start:end],
                        response_len=r_len,
                        temperature=algo.distill_temperature,
                    )
                    cur_lp = fwd["token_logprobs"]

                    # Open-MOPD Fix #3: Student Reward Refresh on inner epochs > 0
                    sub_adv = advantages_tensor[start:end]
                    if (
                        inner_ep > 0
                        and algo.student_reward_refresh
                        and teacher_lp_tensor is not None
                        and algo.discount_gamma == 0.0
                    ):
                        sub_adv = (
                            (teacher_lp_tensor[start:end] - cur_lp.detach())
                            .clamp(-algo.token_advantage_clip, algo.token_advantage_clip)
                            * active_mask_tensor[start:end]
                        )

                    loss, l_metrics = compute_clipped_policy_gradient_loss(
                        current_logprobs=cur_lp,
                        behavior_logprobs=rollout.behavior_logprobs[start:end],
                        advantages=sub_adv,
                        loss_mask=active_mask_tensor[start:end],
                        clip_low=algo.ppo_clip_eps,
                        clip_high=algo.ppo_clip_high,
                        sample_weights=sample_weights[start:end],
                        ref_logprobs=ref_lp_tensor[start:end] if ref_lp_tensor is not None else None,
                        kl_anchor_coef=algo.kl_anchor_coef,
                        global_denom=global_denom,
                    )

                loss.backward()
                active_tokens = float(active_mask_tensor[start:end].sum().item())
                epoch_active_tokens += active_tokens
                for key, value in l_metrics.items():
                    if key.startswith("loss/"):
                        epoch_loss_sums[key] = epoch_loss_sums.get(key, 0.0) + value
                    else:
                        epoch_policy_sums[key] = (
                            epoch_policy_sums.get(key, 0.0) + value * active_tokens
                        )

                if inner_ep == inner_epochs - 1 and start == 0:
                    step_metrics.update(
                        compute_staleness_drift_stats(
                            cur_lp.detach().cpu().numpy(),
                            rollout.behavior_logprobs[start:end].detach().cpu().numpy(),
                            active_mask_np[start:end],
                        )
                    )

            last_loss_metrics = dict(epoch_loss_sums)
            if epoch_active_tokens > 0.0:
                last_loss_metrics.update(
                    {key: value / epoch_active_tokens for key, value in epoch_policy_sums.items()}
                )
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.cfg.train.max_grad_norm)
            self.optimizer.step()
            self.lr_scheduler.step()

        step_metrics.update(last_loss_metrics)
        return step_metrics

    def evaluate(self, step_idx: int) -> Dict[str, Any]:
        """Evaluates student greedy/low-temp performance per domain + MOPD NCIS & Open-MOPD HRR."""
        if not self.eval_examples:
            return {}

        by_domain_scores: Dict[str, List[float]] = {d: [] for d in self.sampler.active_domains}
        eval_temp = 0.6 if self.cfg.model.enable_thinking else 0.0
        eval_top_p = 0.95 if self.cfg.model.enable_thinking else 1.0
        domain_think_map = {
            d: spec.enable_thinking
            for d, spec in self.cfg.model.teachers.items()
            if spec.enable_thinking is not None
        }
        eval_bs = 12
        for start in range(0, len(self.eval_examples), eval_bs):
            sub_prompts = self.eval_examples[start : start + eval_bs]
            rollout = generate_on_policy_rollouts(
                student_model=self.student,
                tokenizer=self.tokenizer,
                prompts=sub_prompts,
                group_size=1,
                max_prompt_length=self.cfg.data.max_prompt_length,
                max_new_tokens=self.cfg.data.eval_max_new_tokens,
                temperature=eval_temp,
                top_p=eval_top_p,
                enable_thinking=self.cfg.model.enable_thinking,
                domain_thinking_map=domain_think_map or None,
                gen_micro_batch_size=12,
                logprob_micro_batch_size=max(self.cfg.train.micro_batch_size, 1),
            )
            for ex, txt in zip(rollout.examples, rollout.response_texts):
                sc = verify_example_response(ex, txt)
                by_domain_scores.setdefault(ex.domain, []).append(sc)

        domain_means = {
            d: float(np.mean(vals)) for d, vals in by_domain_scores.items() if len(vals) > 0
        }
        self.budget_tracker.update_student_eval_scores(domain_means)
        integ = compute_capability_integration_metrics(
            student_scores=domain_means,
            teacher_scores=self.cfg.algorithm.teacher_reference_scores,
            base_scores=self.cfg.algorithm.base_reference_scores,
        )
        summary = {"step": step_idx, "domain_accuracy": domain_means, **integ}
        with self.eval_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")
        return summary

    def save_checkpoint(self, tag: str) -> Path:
        ckpt_dir = self.out_dir / f"checkpoint-{tag}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.student.save_pretrained(ckpt_dir)
        self.tokenizer.save_pretrained(ckpt_dir)
        return ckpt_dir

    def train(self) -> None:
        algo = self.cfg.algorithm
        group_sz = self.cfg.data.group_size if algo.name in ("grpo_rlvr", "opd_hybrid_rlvr") else 1

        for step in range(1, self.cfg.train.total_steps + 1):
            t0 = time.time()
            prompts = self.sampler.sample_batch(self.cfg.data.rollout_prompts_per_step)

            if algo.name == "off_policy_sft":
                rollout = self._build_off_policy_sft_batch(prompts)
            else:
                domain_think_map = {
                    d: spec.enable_thinking
                    for d, spec in self.cfg.model.teachers.items()
                    if spec.enable_thinking is not None
                }
                rollout = generate_on_policy_rollouts(
                    student_model=self.student,
                    tokenizer=self.tokenizer,
                    prompts=prompts,
                    group_size=group_sz,
                    max_prompt_length=self.cfg.data.max_prompt_length,
                    max_new_tokens=self.cfg.data.max_new_tokens,
                    temperature=self.cfg.train.temperature,
                    top_p=self.cfg.train.top_p,
                    enable_thinking=self.cfg.model.enable_thinking,
                    domain_thinking_map=domain_think_map or None,
                    off_policy_fraction=(1.0 - algo.on_policy_fraction),
                    rng_seed=self.cfg.train.seed + step,
                    gen_micro_batch_size=max(self.cfg.data.rollout_prompts_per_step, 12),
                    logprob_micro_batch_size=max(self.cfg.train.micro_batch_size, 1),
                )

            metrics = self._run_update_on_rollout(rollout, step_idx=step)
            metrics["step"] = step
            metrics["step_time_sec"] = round(time.time() - t0, 3)

            with self.metrics_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(metrics, ensure_ascii=False) + "\n")

            if step % self.cfg.train.log_every == 0 or step == 1:
                print(
                    f"[Step {step}/{self.cfg.train.total_steps} | {metrics['step_time_sec']:.1f}s] "
                    + " | ".join(
                        f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in sorted(metrics.items())
                        if k.startswith(("loss/", "verifier/", "token_share/", "probe/token_share_gini", "probe/mean_teacher"))
                    ),
                    flush=True,
                )

            if self.cfg.train.use_wandb:
                import wandb

                wandb.log(metrics, step=step)

            if self.cfg.train.eval_every > 0 and step % self.cfg.train.eval_every == 0:
                print(f"[Eval @ Step {step}] Running validation ({len(self.eval_examples)} examples)...", flush=True)
                eval_res = self.evaluate(step_idx=step)
                if eval_res:
                    print(
                        f"[Eval @ Step {step}] NCIS={eval_res['ncis']:.4f} | "
                        f"HeadroomRecovery={eval_res['headroom_recovery_ratio']:.4f} | "
                        f"Domains={eval_res['domain_accuracy']}",
                        flush=True,
                    )

            if self.cfg.train.save_every > 0 and step % self.cfg.train.save_every == 0:
                self.save_checkpoint(f"step-{step}")

        self.save_checkpoint("final")
