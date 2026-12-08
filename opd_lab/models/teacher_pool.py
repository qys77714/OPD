from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

import requests

from opd_lab.config import TeacherSpec, resolve_model_path
from opd_lab.models.rollout import (
    RolloutBatch,
    apply_qwen_chat_template,
    forward_response_logprobs_microbatched,
)

if TYPE_CHECKING:
    import torch


class MultiTeacherPool:
    """
    Unified Teacher Scoring & Routing Pool supporting:
      1. `local_hf`: Loads 1 or N domain-specialist HuggingFace CausalLM teachers (`math`, `code`, `if`,
         or `default` for single-teacher OPD). Supports dedicated GPU pinning (`cuda:1`) OR `cpu_offload`
         (streams one teacher onto the student's GPU during `torch.no_grad()` scoring, enabling 3-teacher
         4B MOPD on a single 24GB/48GB GPU!).
      2. `remote_vllm`: Queries an external vLLM / SGLang OpenAI-compatible server via prompt logprobs
         (ideal when distilling huge 30B/32B teachers hosted on separate nodes).
      3. `self_privileged`: Zero-memory OPSD / DAPD mode using a frozen reference model (or the student
         itself) conditioned on privileged ground-truth solutions/hints `C`.
    """

    def __init__(
        self,
        teacher_specs: Dict[str, TeacherSpec],
        tokenizer: Any,
        dtype_str: str = "bfloat16",
        attn_implementation: str = "sdpa",
        fallback_ref_model: Optional[Any] = None,
        max_prompt_length: int = 1024,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if max_prompt_length < 1:
            raise ValueError("max_prompt_length must be positive")
        self.max_prompt_length = max_prompt_length
        self.specs = dict(teacher_specs)
        self.tokenizer = tokenizer
        self.tokenizers: Dict[str, Any] = {}
        self.fallback_ref_model = fallback_ref_model
        self.models: Dict[str, Any] = {}

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(dtype_str, torch.bfloat16)

        # Deduplicate identical checkpoint paths across domains to save GPU RAM
        loaded_by_path: Dict[str, Any] = {}
        for domain, spec in self.specs.items():
            if spec.backend != "local_hf":
                continue
            resolved_t_path = resolve_model_path(spec.model_name_or_path)
            teacher_tokenizer = AutoTokenizer.from_pretrained(
                resolved_t_path, trust_remote_code=True
            )
            # Token IDs from the student rollout can only be scored directly when the
            # teacher uses the same vocabulary mapping. Chat templates may differ.
            if teacher_tokenizer.get_vocab() != tokenizer.get_vocab():
                raise ValueError(
                    f"Teacher '{domain}' tokenizer vocabulary is incompatible with the student; "
                    "exact response token IDs cannot be scored."
                )
            self.tokenizers[domain] = teacher_tokenizer
            cache_key = f"{resolved_t_path}::{spec.device or 'auto'}::{spec.quantization or 'bf16'}"
            if cache_key not in loaded_by_path:
                is_offload = bool(spec.device and spec.device.startswith("cpu_offload"))
                target_dev = "cpu" if is_offload else (spec.device or "cuda")
                quant_cfg = None
                if spec.quantization in ("4bit", "8bit"):
                    from transformers import BitsAndBytesConfig

                    if is_offload:
                        raise ValueError(
                            f"Teacher '{domain}' uses quantization='{spec.quantization}', which must stay resident on a GPU (e.g. device='cuda:1'), not cpu_offload."
                        )
                    if spec.quantization == "4bit":
                        quant_cfg = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=torch_dtype,
                        )
                    else:
                        quant_cfg = BitsAndBytesConfig(load_in_8bit=True)

                load_kwargs: Dict[str, Any] = {
                    "attn_implementation": attn_implementation,
                }
                if quant_cfg is not None:
                    load_kwargs["quantization_config"] = quant_cfg
                    load_kwargs["device_map"] = {"": target_dev}

                try:
                    m = AutoModelForCausalLM.from_pretrained(
                        resolved_t_path,
                        dtype=torch_dtype,
                        **load_kwargs,
                    )
                except TypeError:
                    m = AutoModelForCausalLM.from_pretrained(
                        resolved_t_path,
                        torch_dtype=torch_dtype,
                        **load_kwargs,
                    )
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
                if quant_cfg is None:
                    m.to(target_dev)
                loaded_by_path[cache_key] = m
            self.models[domain] = loaded_by_path[cache_key]

    def resolve_domain_key(self, domain: str) -> str:
        if domain in self.specs:
            return domain
        if "default" in self.specs:
            return "default"
        if len(self.specs) == 1:
            return next(iter(self.specs.keys()))
        raise KeyError(
            f"No teacher configured for domain '{domain}'. Configured teachers: {list(self.specs.keys())}"
        )

    def _score_subset_local_hf(
        self,
        teacher_model: Any,
        spec: TeacherSpec,
        rollout: RolloutBatch,
        indices: List[int],
        student_device: "torch.device",
        topk: Optional[int] = None,
    ) -> Dict[str, "torch.Tensor"]:
        import torch

        offloaded = bool(spec.device and spec.device.startswith("cpu_offload"))
        if offloaded:
            # Support `cpu_offload:cuda:1` so 2x24GB GPUs stream teachers onto GPU 1 without touching GPU 0!
            if spec.device and ":" in spec.device:
                _, target_gpu = spec.device.split(":", 1)
                exec_dev = torch.device(target_gpu)
            elif torch.cuda.is_available() and torch.cuda.device_count() > 1:
                exec_dev = torch.device("cuda:1")
            else:
                exec_dev = student_device
            teacher_model.to(exec_dev)

        t_dev = next(teacher_model.parameters()).device
        teacher_tokenizer = self.tokenizers.get(spec.domain, self.tokenizer)
        prompt_lists: List[List[int]] = []
        for i in indices:
            prompt_ids = apply_qwen_chat_template(
                teacher_tokenizer,
                rollout.examples[i].build_student_messages(),
                enable_thinking=spec.enable_thinking,
                add_generation_prompt=True,
            )
            prompt_lists.append(prompt_ids[-self.max_prompt_length:])

        response_ids = rollout.response_ids[indices]
        response_attn = rollout.loss_mask[indices].to(rollout.attention_mask.dtype)
        prompt_width = max(len(ids) for ids in prompt_lists)
        pad_id = teacher_tokenizer.pad_token_id
        if pad_id is None:
            pad_id = teacher_tokenizer.eos_token_id
        sub_ids = torch.full(
            (len(indices), prompt_width + response_ids.shape[1]),
            int(pad_id),
            dtype=rollout.input_ids.dtype,
            device=t_dev,
        )
        sub_attn = torch.zeros_like(sub_ids)
        for local_i, prompt_ids in enumerate(prompt_lists):
            p_len = len(prompt_ids)
            sub_ids[local_i, prompt_width - p_len : prompt_width] = torch.tensor(
                prompt_ids, dtype=sub_ids.dtype, device=t_dev
            )
            sub_attn[local_i, prompt_width - p_len : prompt_width] = 1
        # Thinking-only templates prefill <think>\n in the prompt. The student
        # may also generate these IDs. Consume them once and keep all returned
        # tensors aligned to the ORIGINAL student response positions.
        prefill = teacher_tokenizer.encode("<think>\n", add_special_tokens=False)
        overlap_lengths: List[int] = []
        score_mask = rollout.loss_mask[indices].clone().to(student_device)
        for local_i, prompt_ids in enumerate(prompt_lists):
            valid_r = int(response_attn[local_i].sum().item())
            response = response_ids[local_i, :valid_r].tolist()
            k = 0
            if prefill and prompt_ids[-len(prefill):] == prefill:
                while k < min(len(prefill), valid_r) and response[k] == prefill[k]:
                    k += 1
            overlap_lengths.append(k)
            score_mask[local_i, :k] = 0
            remaining = valid_r - k
            sub_ids[local_i, prompt_width:prompt_width + remaining] = (
                response_ids[local_i, k:valid_r].to(t_dev)
            )
            sub_attn[local_i, prompt_width:prompt_width + remaining] = 1
        r_len = rollout.response_ids.shape[1]

        out = forward_response_logprobs_microbatched(
            teacher_model,
            input_ids=sub_ids,
            attention_mask=sub_attn,
            response_len=r_len,
            micro_batch_size=2,
            temperature=spec.temperature,
            topk=topk,
        )
        del sub_ids, sub_attn

        # Neutral placeholders for consumed template tokens make the immediate
        # gap zero. score_mask also excludes them after reward refresh and in KL.
        res = {
            "token_logprobs": rollout.behavior_logprobs[indices].clone().to(student_device),
            "entropy": torch.zeros_like(score_mask),
            "score_mask": score_mask,
        }
        for name in ("topk_logprobs", "topk_indices"):
            if name in out:
                res[name] = torch.zeros_like(out[name], device=student_device)
        for local_i, k in enumerate(overlap_lengths):
            valid_r = int(response_attn[local_i].sum().item())
            for name in ("token_logprobs", "entropy", "topk_logprobs", "topk_indices"):
                if name in out:
                    res[name][local_i, k:valid_r] = (
                        out[name][local_i, :valid_r-k].to(student_device)
                    )

        if offloaded:
            teacher_model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return res

    def _score_subset_remote_vllm(
        self,
        spec: TeacherSpec,
        rollout: RolloutBatch,
        indices: List[int],
        student_device: "torch.device",
    ) -> Dict[str, "torch.Tensor"]:
        """
        Scores exact `[prompt_ids || response_ids]` via vLLM `/v1/completions` (`echo=True, max_tokens=0`).
        """
        import torch

        if not spec.api_base:
            raise ValueError(f"Teacher '{spec.domain}' uses remote_vllm but `api_base` is empty.")

        r_len = rollout.response_ids.shape[1]
        p_pad = rollout.input_ids.shape[1] - r_len
        out_lp = torch.zeros((len(indices), r_len), dtype=torch.float32, device=student_device)

        url = spec.api_base.rstrip("/") + "/completions"
        headers = {"Authorization": f"Bearer {spec.api_key}"}

        for local_i, batch_idx in enumerate(indices):
            plen = rollout.prompt_lengths[batch_idx]
            valid_r = int(rollout.loss_mask[batch_idx].sum().item())
            p_ids = rollout.input_ids[batch_idx, p_pad - plen : p_pad].tolist()
            r_ids = rollout.response_ids[batch_idx, :valid_r].tolist()
            seq_ids = p_ids + r_ids

            payload = {
                "model": spec.model_name_or_path,
                "prompt": seq_ids,
                "max_tokens": 0,
                "echo": True,
                "logprobs": 1,
                "temperature": spec.temperature,
            }
            resp = requests.post(url, json=payload, headers=headers, timeout=60)
            resp.raise_for_status()
            token_lps = resp.json()["choices"][0]["logprobs"]["token_logprobs"]
            resp_slice = token_lps[plen : plen + valid_r]
            clean_vals = [float(x) if x is not None else 0.0 for x in resp_slice]
            out_lp[local_i, : len(clean_vals)] = torch.tensor(clean_vals, device=student_device)

        return {
            "token_logprobs": out_lp,
            "entropy": torch.zeros_like(out_lp),
        }

    def score_rollouts_routed(
        self,
        rollout: RolloutBatch,
        topk: Optional[int] = None,
    ) -> Dict[str, "torch.Tensor"]:
        """
        Routes each sample in `rollout` to its domain-matched teacher (`math`, `code`, `if`, or `default`)
        and reassembles `(B, R)` teacher token log-probabilities (plus optional `(B, R, K)` top-K tensors).
        `score_mask` excludes student tokens already consumed by a teacher template
        prefill, while every returned tensor retains the original response coordinates.
        """
        import torch

        student_device = rollout.input_ids.device
        bsz, r_len = rollout.response_ids.shape
        all_lp = torch.zeros((bsz, r_len), dtype=torch.float32, device=student_device)
        all_ent = torch.zeros((bsz, r_len), dtype=torch.float32, device=student_device)
        all_score_mask = rollout.loss_mask.clone()
        all_tk_lp: Optional[torch.Tensor] = None
        all_tk_idx: Optional[torch.Tensor] = None

        # Group batch indices by resolved teacher domain key
        buckets: Dict[str, List[int]] = {}
        for idx, ex in enumerate(rollout.examples):
            key = self.resolve_domain_key(ex.domain)
            buckets.setdefault(key, []).append(idx)

        for key, idxs in buckets.items():
            spec = self.specs[key]
            if spec.backend == "local_hf":
                sub = self._score_subset_local_hf(
                    self.models[key], spec, rollout, idxs, student_device, topk=topk
                )
            elif spec.backend == "remote_vllm":
                sub = self._score_subset_remote_vllm(spec, rollout, idxs, student_device)
            elif spec.backend == "self_privileged":
                sub = self.score_privileged_self_teacher(
                    self.fallback_ref_model,
                    rollout,
                    enable_thinking=spec.enable_thinking,
                    subset_indices=idxs,
                    topk=topk,
                )
            else:
                raise ValueError(f"Unsupported backend: {spec.backend}")

            idx_t = torch.tensor(idxs, dtype=torch.long, device=student_device)
            all_lp[idx_t] = sub["token_logprobs"]
            all_ent[idx_t] = sub["entropy"]
            if "score_mask" in sub:
                all_score_mask[idx_t] = sub["score_mask"]
            if "topk_logprobs" in sub:
                k_dim = sub["topk_logprobs"].shape[-1]
                if all_tk_lp is None:
                    all_tk_lp = torch.zeros((bsz, r_len, k_dim), dtype=torch.float32, device=student_device)
                    all_tk_idx = torch.zeros((bsz, r_len, k_dim), dtype=torch.long, device=student_device)
                all_tk_lp[idx_t] = sub["topk_logprobs"]
                all_tk_idx[idx_t] = sub["topk_indices"]

        result: Dict[str, torch.Tensor] = {
            "token_logprobs": all_lp,
            "entropy": all_ent,
            "score_mask": all_score_mask,
        }
        if all_tk_lp is not None and all_tk_idx is not None:
            result["topk_logprobs"] = all_tk_lp
            result["topk_indices"] = all_tk_idx
        return result

    def score_privileged_self_teacher(
        self,
        ref_or_student_model: Any,
        rollout: RolloutBatch,
        enable_thinking: Optional[bool] = True,
        subset_indices: Optional[List[int]] = None,
        topk: Optional[int] = None,
    ) -> Dict[str, "torch.Tensor"]:
        """
        Scores student rollout tokens `y_{1:R}` under privileged context `(x, C)` for OPSD & DAPD!
        """
        import torch

        if ref_or_student_model is None:
            raise ValueError("`ref_or_student_model` is required for OPSD / DAPD self-distillation.")

        device = rollout.input_ids.device
        m_dev = next(ref_or_student_model.parameters()).device
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )

        idxs = subset_indices if subset_indices is not None else list(range(len(rollout.examples)))
        priv_prompts: List[List[int]] = []
        for i in idxs:
            ex = rollout.examples[i]
            ids = apply_qwen_chat_template(
                self.tokenizer,
                ex.build_privileged_teacher_messages(),
                enable_thinking=enable_thinking,
                add_generation_prompt=True,
            )
            priv_prompts.append(ids[-1536:])

        n_sub = len(idxs)
        p_pad = max(len(p) for p in priv_prompts)
        r_len = rollout.response_ids.shape[1]

        p_tensor = torch.full((n_sub, p_pad), pad_id, dtype=torch.long, device=m_dev)
        p_attn = torch.zeros((n_sub, p_pad), dtype=torch.long, device=m_dev)
        for local_i, ids in enumerate(priv_prompts):
            plen = len(ids)
            p_tensor[local_i, p_pad - plen :] = torch.tensor(ids, dtype=torch.long, device=m_dev)
            p_attn[local_i, p_pad - plen :] = 1

        sub_resp = rollout.response_ids[idxs].to(m_dev)
        sub_mask = rollout.loss_mask[idxs].long().to(m_dev)
        full_ids = torch.cat([p_tensor, sub_resp], dim=1)
        full_attn = torch.cat([p_attn, sub_mask], dim=1)

        was_training = ref_or_student_model.training
        ref_or_student_model.eval()
        out = forward_response_logprobs_microbatched(
            ref_or_student_model,
            input_ids=full_ids,
            attention_mask=full_attn,
            response_len=r_len,
            micro_batch_size=2,
            topk=topk,
        )
        if was_training:
            ref_or_student_model.train()

        res = {
            "token_logprobs": out["token_logprobs"].to(device),
            "entropy": out["entropy"].to(device),
        }
        if "topk_logprobs" in out:
            res["topk_logprobs"] = out["topk_logprobs"].to(device)
            res["topk_indices"] = out["topk_indices"].to(device)
        return res

    def score_all_teachers_for_disagreement_probe(
        self,
        rollout: RolloutBatch,
        max_probe_samples: int = 4,
    ) -> Dict[str, "torch.Tensor"]:
        """
        Evaluates EVERY local_hf teacher on a subset of student rollouts to measure
        pairwise token-level disagreement (reproducing Open-MOPD Section 3 diagnostic!).
        """
        student_device = rollout.input_ids.device
        probe_n = min(len(rollout.examples), max_probe_samples)
        probe_indices = list(range(probe_n))
        by_domain: Dict[str, torch.Tensor] = {}
        for domain, spec in self.specs.items():
            if spec.backend == "local_hf" and domain in self.models:
                sub = self._score_subset_local_hf(
                    self.models[domain], spec, rollout, probe_indices, student_device, topk=None
                )
                by_domain[domain] = sub["token_logprobs"]
        return by_domain
