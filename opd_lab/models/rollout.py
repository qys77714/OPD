from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from opd_lab.data.schema import OPDExample

if TYPE_CHECKING:
    import torch


@dataclass
class RolloutBatch:
    """
    Token-aligned rollout container avoiding any string re-tokenization boundary shift.
      - `input_ids`: (B, P + R) padded left/right token IDs = [prompt || response]
      - `attention_mask`: (B, P + R)
      - `response_ids`: (B, R) exact generated token IDs
      - `loss_mask`: (B, R) 1.0 on valid generated assistant tokens (up to EOS), 0.0 on padding
      - `behavior_logprobs`: (B, R) log pi_old(y_t | x, y_<t) recorded at rollout time
      - `prompt_lengths`: list of exact prompt lengths per sample
      - `response_texts`: decoded assistant responses (for deterministic verifiers)
      - `examples`: corresponding `OPDExample` objects (expanded by `group_size`)
    """

    input_ids: "torch.Tensor"
    attention_mask: "torch.Tensor"
    response_ids: "torch.Tensor"
    loss_mask: "torch.Tensor"
    behavior_logprobs: "torch.Tensor"
    prompt_lengths: List[int]
    response_texts: List[str]
    examples: List[OPDExample]


def apply_qwen_chat_template(
    tokenizer: Any,
    messages: List[Dict[str, str]],
    enable_thinking: Optional[bool] = True,
    add_generation_prompt: bool = True,
) -> List[int]:
    """
    Applies Qwen3 / Qwen3.5 chat template safely, passing `enable_thinking` when supported.
    Handles both list[int] and transformers >= 5.0 BatchEncoding return types.
    """
    kwargs: Dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
    }
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    try:
        token_ids = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        token_ids = tokenizer.apply_chat_template(messages, **kwargs)

    if hasattr(token_ids, "input_ids"):
        token_ids = token_ids.input_ids
    elif isinstance(token_ids, dict) and "input_ids" in token_ids:
        token_ids = token_ids["input_ids"]
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    return [int(x) for x in token_ids]


def _unwrap_backbone_and_lm_head(model: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """
    Extracts `(decoder_backbone, lm_head)` from either a plain HuggingFace CausalLM
    (e.g. `Qwen3ForCausalLM`) or a `PeftModelForCausalLM` wrapper so we can compute
    hidden states `(B, P + R, D)` WITHOUT materializing multi-GB `(B, P + R, 151936)`
    float32 prompt+response logits!
    """
    causal_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(causal_lm, "model", None)
    lm_head = getattr(causal_lm, "lm_head", None)
    if backbone is not None and lm_head is not None:
        return backbone, lm_head
    return None, None


def _compute_chunk_sampled_logprob(
    lm_head: Any,
    sub_hidden: "torch.Tensor",
    sub_targets: "torch.Tensor",
    inv_temp: float,
) -> "torch.Tensor":
    """
    Memory-minimal differentiable token logprob on a small slice `(B, C, D)`:
        log pi(y_t) = logit(y_t)/T - logsumexp(logits/T)
    Checkpointed during training so `(B, C, 151936)` logits are immediately freed!
    """
    import torch

    logits = lm_head(sub_hidden).float() * inv_temp
    lse = torch.logsumexp(logits, dim=-1)
    chosen = torch.gather(logits, dim=-1, index=sub_targets.unsqueeze(-1)).squeeze(-1)
    return chosen - lse


def forward_response_logprobs(
    model: Any,
    input_ids: "torch.Tensor",
    attention_mask: "torch.Tensor",
    response_len: int,
    temperature: float = 1.0,
    topk: Optional[int] = None,
    compute_entropy: bool = False,
    chunk_size: int = 128,
) -> Dict[str, "torch.Tensor"]:
    """
    Computes exact causal next-token logprobs over the last `response_len` tokens of `input_ids`
    using backbone hidden-state slicing + 128-token chunked `lm_head` projection.
    Reduces peak 151,936-vocab logit memory on RTX 4090 (24GB) from ~9.3 GiB to ~0.14 GiB!
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    total_len = input_ids.shape[1]
    p_pad = total_len - response_len
    resp_targets = input_ids[:, p_pad:total_len]
    inv_temp = 1.0 / max(temperature, 1e-5)

    backbone, lm_head = _unwrap_backbone_and_lm_head(model)
    if backbone is not None and lm_head is not None:
        hidden_out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden_states = hidden_out[0] if isinstance(hidden_out, tuple) else hidden_out.last_hidden_state
        resp_hidden = hidden_states[:, p_pad - 1 : total_len - 1, :]
        del hidden_out, hidden_states

        lp_chunks: List[torch.Tensor] = []
        ent_chunks: List[torch.Tensor] = []
        tk_lp_chunks: List[torch.Tensor] = []
        tk_idx_chunks: List[torch.Tensor] = []

        need_grad = torch.is_grad_enabled() and resp_hidden.requires_grad

        for start in range(0, response_len, chunk_size):
            end = min(start + chunk_size, response_len)
            sub_h = resp_hidden[:, start:end, :]
            sub_t = resp_targets[:, start:end]

            if need_grad and topk is None:
                sub_lp = checkpoint(
                    _compute_chunk_sampled_logprob,
                    lm_head,
                    sub_h,
                    sub_t,
                    inv_temp,
                    use_reentrant=False,
                )
                lp_chunks.append(sub_lp)
                if compute_entropy:
                    with torch.no_grad():
                        lg = lm_head(sub_h.detach()).float() * inv_temp
                        lprobs = F.log_softmax(lg, dim=-1)
                        ent_chunks.append(-(lprobs.exp() * lprobs).sum(dim=-1))
            else:
                lg = lm_head(sub_h).float() * inv_temp
                lprobs = F.log_softmax(lg, dim=-1)
                sub_lp = torch.gather(lprobs, dim=-1, index=sub_t.unsqueeze(-1)).squeeze(-1)
                lp_chunks.append(sub_lp)
                if compute_entropy:
                    with torch.no_grad():
                        ent_chunks.append(-(lprobs.detach().exp() * lprobs.detach()).sum(dim=-1))
                if topk is not None and topk > 0:
                    k = min(int(topk), lprobs.shape[-1])
                    tk_lp, tk_idx = torch.topk(lprobs, k=k, dim=-1)
                    tk_lp_chunks.append(tk_lp)
                    tk_idx_chunks.append(tk_idx)
                del lg, lprobs

        token_lp = torch.cat(lp_chunks, dim=1)
        entropy = (
            torch.cat(ent_chunks, dim=1)
            if ent_chunks
            else torch.zeros_like(token_lp)
        )
        res: Dict[str, torch.Tensor] = {"token_logprobs": token_lp, "entropy": entropy}
        if tk_lp_chunks:
            res["topk_logprobs"] = torch.cat(tk_lp_chunks, dim=1)
            res["topk_indices"] = torch.cat(tk_idx_chunks, dim=1)
        return res

    # Fallback for custom architectures without standard `.model` + `.lm_head`
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        logits_to_keep=response_len + 1,
    )
    resp_logits = outputs.logits[:, -response_len - 1 : -1, :].float() * inv_temp
    lprobs = F.log_softmax(resp_logits, dim=-1)
    sampled_lp = torch.gather(lprobs, dim=-1, index=resp_targets.unsqueeze(-1)).squeeze(-1)
    res = {"token_logprobs": sampled_lp, "entropy": torch.zeros_like(sampled_lp)}
    if topk is not None and topk > 0:
        k = min(int(topk), lprobs.shape[-1])
        tk_lp, tk_idx = torch.topk(lprobs, k=k, dim=-1)
        res["topk_logprobs"] = tk_lp
        res["topk_indices"] = tk_idx
    return res


def forward_chunked_logit_distillation_loss(
    model: Any,
    input_ids: "torch.Tensor",
    attention_mask: "torch.Tensor",
    response_len: int,
    teacher_topk_logprobs: "torch.Tensor",
    teacher_topk_indices: "torch.Tensor",
    loss_mask: "torch.Tensor",
    mode: str = "reverse_kl",
    jsd_beta: float = 0.5,
    temperature: float = 1.0,
    sample_weights: Optional["torch.Tensor"] = None,
    global_denom: Optional["torch.Tensor"] = None,
    chunk_size: int = 128,
) -> Tuple["torch.Tensor", Dict[str, float]]:
    """
    Computes differentiable Top-K + Tail-Bucket KL/JSD loss chunk-by-chunk over `response_len`
    so `opd_logit_kl` (Qwen3 / GKD) ALSO stays under ~0.2 GiB transient logit VRAM on 24GB GPUs!
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    eps = 1e-7
    total_len = input_ids.shape[1]
    p_pad = total_len - response_len
    inv_temp = 1.0 / max(temperature, 1e-5)

    mask = loss_mask.float()
    weights = sample_weights.float() if sample_weights is not None else torch.ones_like(mask)
    eff_mask = mask * weights
    denom = (global_denom if global_denom is not None else eff_mask.sum()).clamp_min(1e-8)

    backbone, lm_head = _unwrap_backbone_and_lm_head(model)
    assert backbone is not None and lm_head is not None, "Chunked logit KL requires CausalLM with .model and .lm_head"

    hidden_out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden_states = hidden_out[0] if isinstance(hidden_out, tuple) else hidden_out.last_hidden_state
    resp_hidden = hidden_states[:, p_pad - 1 : total_len - 1, :]
    del hidden_out, hidden_states

    def _chunk_kl_sum(
        sub_h: "torch.Tensor",
        sub_t_lp: "torch.Tensor",
        sub_t_idx: "torch.Tensor",
        sub_w_mask: "torch.Tensor",
    ) -> "torch.Tensor":
        s_lprobs_full = F.log_softmax(lm_head(sub_h).float() * inv_temp, dim=-1)
        s_tk_lp = torch.gather(s_lprobs_full, dim=-1, index=sub_t_idx)

        p_t = sub_t_lp.float().exp().clamp(eps, 1.0)
        p_s = s_tk_lp.exp().clamp(eps, 1.0)
        tail_t = (1.0 - p_t.sum(dim=-1, keepdim=True)).clamp(eps, 1.0)
        tail_s = (1.0 - p_s.sum(dim=-1, keepdim=True)).clamp(eps, 1.0)

        dist_t = torch.cat([p_t, tail_t], dim=-1)
        dist_s = torch.cat([p_s, tail_s], dim=-1)
        dist_t = dist_t / dist_t.sum(dim=-1, keepdim=True)
        dist_s = dist_s / dist_s.sum(dim=-1, keepdim=True)

        log_t = torch.log(dist_t.clamp_min(eps))
        log_s = torch.log(dist_s.clamp_min(eps))

        if mode == "forward_kl":
            div = (dist_t * (log_t - log_s)).sum(dim=-1)
        elif mode == "reverse_kl":
            div = (dist_s * (log_s - log_t)).sum(dim=-1)
        elif mode == "jsd":
            m = (jsd_beta * dist_t + (1.0 - jsd_beta) * dist_s).clamp_min(eps)
            log_m = torch.log(m)
            div = jsd_beta * (dist_t * (log_t - log_m)).sum(dim=-1) + (1.0 - jsd_beta) * (
                dist_s * (log_s - log_m)
            ).sum(dim=-1)
        else:
            raise ValueError(f"Unknown divergence mode: {mode}")
        return (div * sub_w_mask).sum()

    chunk_losses: List[torch.Tensor] = []
    for start in range(0, response_len, chunk_size):
        end = min(start + chunk_size, response_len)
        c_sum = checkpoint(
            _chunk_kl_sum,
            resp_hidden[:, start:end, :],
            teacher_topk_logprobs[:, start:end, :],
            teacher_topk_indices[:, start:end, :],
            eff_mask[:, start:end],
            use_reentrant=False,
        )
        chunk_losses.append(c_sum)

    loss = torch.stack(chunk_losses).sum() / denom
    return loss, {f"loss/logit_{mode}": float(loss.detach().item())}


def forward_response_logprobs_microbatched(
    model: Any,
    input_ids: "torch.Tensor",
    attention_mask: "torch.Tensor",
    response_len: int,
    micro_batch_size: int = 2,
    temperature: float = 1.0,
    topk: Optional[int] = None,
) -> Dict[str, "torch.Tensor"]:
    """
    VRAM-safe micro-batched `torch.no_grad()` wrapper around `forward_response_logprobs`.
    """
    import torch

    bsz = input_ids.shape[0]
    mb = max(micro_batch_size, 1)
    lp_list: List[torch.Tensor] = []
    ent_list: List[torch.Tensor] = []
    tk_lp_list: List[torch.Tensor] = []
    tk_idx_list: List[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, bsz, mb):
            end = min(start + mb, bsz)
            sub = forward_response_logprobs(
                model,
                input_ids=input_ids[start:end],
                attention_mask=attention_mask[start:end],
                response_len=response_len,
                temperature=temperature,
                topk=topk,
            )
            lp_list.append(sub["token_logprobs"].detach())
            ent_list.append(sub["entropy"].detach())
            if "topk_logprobs" in sub:
                tk_lp_list.append(sub["topk_logprobs"].detach())
                tk_idx_list.append(sub["topk_indices"].detach())

    res: Dict[str, torch.Tensor] = {
        "token_logprobs": torch.cat(lp_list, dim=0),
        "entropy": torch.cat(ent_list, dim=0),
    }
    if tk_lp_list:
        res["topk_logprobs"] = torch.cat(tk_lp_list, dim=0)
        res["topk_indices"] = torch.cat(tk_idx_list, dim=0)
    return res


def generate_on_policy_rollouts(
    student_model: Any,
    tokenizer: Any,
    prompts: List[OPDExample],
    group_size: int = 1,
    max_prompt_length: int = 1024,
    max_new_tokens: int = 1024,
    temperature: float = 1.0,
    top_p: float = 0.95,
    enable_thinking: Optional[bool] = True,
    domain_thinking_map: Optional[Dict[str, Optional[bool]]] = None,
    domain_max_tokens_map: Optional[Dict[str, int]] = None,
    off_policy_fraction: float = 0.0,
    rng_seed: Optional[int] = None,
    gen_micro_batch_size: int = 12,
    logprob_micro_batch_size: int = 2,
) -> RolloutBatch:
    """
    Generates on-policy student rollouts `y ~ pi_student(. | x)` with:
      1. Temporary `merge_adapter()` on PeftModel during `.generate()` (~1.8x faster decoding!).
      2. Explicit `use_cache=True` KV-cache enforcement.
      3. Per-domain thinking/length bucketing (concise `if` prompts run fast with `enable_thinking=False`
         and `max_new_tokens=384` in 1 batch; `math`+`code` run in 1 single parallel batch instead of 3!).
    """
    import random
    import torch

    device = next(student_model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    expanded_examples: List[OPDExample] = []
    prompt_id_lists: List[List[int]] = []
    for ex in prompts:
        dom_think = (
            domain_thinking_map[ex.domain]
            if (domain_thinking_map and ex.domain in domain_thinking_map)
            else enable_thinking
        )
        p_ids = apply_qwen_chat_template(
            tokenizer,
            ex.build_student_messages(),
            enable_thinking=dom_think,
            add_generation_prompt=True,
        )
        if len(p_ids) > max_prompt_length:
            p_ids = p_ids[-max_prompt_length:]
        for _ in range(group_size):
            expanded_examples.append(ex)
            prompt_id_lists.append(p_ids)

    bsz = len(expanded_examples)
    p_pad = max(len(x) for x in prompt_id_lists)

    prompt_tensor = torch.full((bsz, p_pad), pad_id, dtype=torch.long, device=device)
    prompt_attn = torch.zeros((bsz, p_pad), dtype=torch.long, device=device)
    prompt_lengths: List[int] = []
    for i, ids in enumerate(prompt_id_lists):
        plen = len(ids)
        prompt_lengths.append(plen)
        prompt_tensor[i, p_pad - plen :] = torch.tensor(ids, dtype=torch.long, device=device)
        prompt_attn[i, p_pad - plen :] = 1

    was_training = student_model.training
    student_model.eval()

    use_off_policy = (
        off_policy_fraction > 0.0
        and random.Random(rng_seed).random() < off_policy_fraction
        and all(bool(ex.teacher_response.strip()) for ex in expanded_examples)
    )

    with torch.no_grad():
        if use_off_policy:
            resp_lists: List[List[int]] = []
            for ex in expanded_examples:
                r_ids = tokenizer.encode(ex.teacher_response, add_special_tokens=False)
                if eos_id is not None:
                    r_ids = r_ids + [eos_id]
                resp_lists.append(r_ids[:max_new_tokens])
            r_len = max(max(len(r) for r in resp_lists), 1)
            response_ids = torch.full((bsz, r_len), pad_id, dtype=torch.long, device=device)
            loss_mask = torch.zeros((bsz, r_len), dtype=torch.float32, device=device)
            for i, r in enumerate(resp_lists):
                response_ids[i, : len(r)] = torch.tensor(r, dtype=torch.long, device=device)
                loss_mask[i, : len(r)] = 1.0
        else:
            # Force KV-cache ON during generation (gradient_checkpointing sets config.use_cache=False!)
            base_m = student_model.get_base_model() if hasattr(student_model, "get_base_model") else student_model
            prev_cache_top = getattr(getattr(student_model, "config", None), "use_cache", True)
            prev_cache_base = getattr(getattr(base_m, "config", None), "use_cache", True)
            if hasattr(student_model, "config"):
                student_model.config.use_cache = True
            if hasattr(base_m, "config"):
                base_m.config.use_cache = True

            # Group by short (`if`) vs long (`math`/`code`) buckets so each bucket runs in ONE fast parallel call!
            short_indices = [i for i, ex in enumerate(expanded_examples) if ex.domain == "if"]
            long_indices = [i for i, ex in enumerate(expanded_examples) if ex.domain != "if"]
            buckets: List[Tuple[List[int], int]] = []
            if short_indices:
                short_cap = (
                    domain_max_tokens_map["if"]
                    if (domain_max_tokens_map and "if" in domain_max_tokens_map)
                    else min(max_new_tokens, 384)
                )
                buckets.append((short_indices, short_cap))
            if long_indices:
                buckets.append((long_indices, max_new_tokens))

            # Temporarily merge LoRA adapters during `.generate()` to eliminate 252 extra Python matmuls/token!
            merged_lora = False
            if hasattr(student_model, "merge_adapter") and hasattr(student_model, "unmerge_adapter"):
                try:
                    student_model.merge_adapter()
                    merged_lora = True
                except Exception:
                    merged_lora = False

            per_orig_resp: Dict[int, torch.Tensor] = {}
            g_mb = max(gen_micro_batch_size, 1)
            try:
                for b_idxs, cap_tokens in buckets:
                    for start in range(0, len(b_idxs), g_mb):
                        sub_idxs = b_idxs[start : start + g_mb]
                        do_samp = temperature > 1e-4
                        gen_kwargs: Dict[str, Any] = {
                            "input_ids": prompt_tensor[sub_idxs],
                            "attention_mask": prompt_attn[sub_idxs],
                            "max_new_tokens": cap_tokens,
                            "do_sample": do_samp,
                            "use_cache": True,
                            "pad_token_id": pad_id,
                            "eos_token_id": eos_id,
                        }
                        if do_samp:
                            gen_kwargs["temperature"] = temperature
                            gen_kwargs["top_p"] = top_p
                        sub_gen = student_model.generate(**gen_kwargs)
                        sub_resp = sub_gen[:, p_pad:]
                        if sub_resp.shape[1] == 0:
                            sub_resp = torch.full((len(sub_idxs), 1), eos_id or pad_id, dtype=torch.long, device=device)
                        for local_j, orig_i in enumerate(sub_idxs):
                            per_orig_resp[orig_i] = sub_resp[local_j]
            finally:
                if merged_lora:
                    student_model.unmerge_adapter()
                if hasattr(student_model, "config"):
                    student_model.config.use_cache = prev_cache_top
                if hasattr(base_m, "config"):
                    base_m.config.use_cache = prev_cache_base

            r_len = max(t.shape[0] for t in per_orig_resp.values())
            response_ids = torch.full((bsz, r_len), pad_id, dtype=torch.long, device=device)
            for orig_i, t in per_orig_resp.items():
                response_ids[orig_i, : t.shape[0]] = t
            del per_orig_resp

            loss_mask = torch.ones((bsz, r_len), dtype=torch.float32, device=device)
            if eos_id is not None:
                is_eos = response_ids == eos_id
                eos_cumsum = torch.cumsum(is_eos.long(), dim=1)
                prior_eos = torch.cat(
                    [torch.zeros((bsz, 1), dtype=torch.long, device=device), eos_cumsum[:, :-1]],
                    dim=1,
                )
                loss_mask = (prior_eos == 0).float()

        full_ids = torch.cat([prompt_tensor, response_ids], dim=1)
        full_attn = torch.cat([prompt_attn, loss_mask.long()], dim=1)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Micro-batched behavior logprob computation
        beh_out = forward_response_logprobs_microbatched(
            student_model,
            input_ids=full_ids,
            attention_mask=full_attn,
            response_len=r_len,
            micro_batch_size=logprob_micro_batch_size,
            temperature=temperature,
        )
        behavior_logprobs = beh_out["token_logprobs"]

    if was_training:
        student_model.train()

    response_texts: List[str] = []
    for i in range(bsz):
        valid_len = int(loss_mask[i].sum().item())
        valid_ids = response_ids[i, :valid_len].tolist()
        response_texts.append(tokenizer.decode(valid_ids, skip_special_tokens=True))

    return RolloutBatch(
        input_ids=full_ids,
        attention_mask=full_attn,
        response_ids=response_ids,
        loss_mask=loss_mask,
        behavior_logprobs=behavior_logprobs,
        prompt_lengths=prompt_lengths,
        response_texts=response_texts,
        examples=expanded_examples,
    )
