from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional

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
    Falls back cleanly for non-Qwen or older tokenizers.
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

    # In transformers >= 5.0, `apply_chat_template(..., tokenize=True)` returns BatchEncoding
    if hasattr(token_ids, "input_ids"):
        token_ids = token_ids.input_ids
    elif isinstance(token_ids, dict) and "input_ids" in token_ids:
        token_ids = token_ids["input_ids"]
    if token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    return [int(x) for x in token_ids]


def forward_response_logprobs(
    model: Any,
    input_ids: "torch.Tensor",
    attention_mask: "torch.Tensor",
    response_len: int,
    temperature: float = 1.0,
    topk: Optional[int] = None,
    return_logits: bool = False,
    chunk_size: int = 256,
) -> Dict[str, "torch.Tensor"]:
    """
    Computes exact causal next-token logprobs over the last `response_len` tokens of `input_ids`.
    Chunks along the sequence dimension (`chunk_size=256`) so 151,936-vocab fp32 `log_softmax`
    never allocates multi-GB transient tensors on 24GB GPUs (e.g. RTX 4090)!
    """
    import torch
    import torch.nn.functional as F

    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    total_len = input_ids.shape[1]
    p_pad = total_len - response_len

    # Slice logits predicting response positions [p_pad ... total_len - 1]
    resp_logits = outputs.logits[:, p_pad - 1 : total_len - 1, :]
    resp_targets = input_ids[:, p_pad:total_len]

    inv_temp = 1.0 / max(temperature, 1e-5)
    lp_chunks: List[torch.Tensor] = []
    ent_chunks: List[torch.Tensor] = []
    tk_lp_chunks: List[torch.Tensor] = []
    tk_idx_chunks: List[torch.Tensor] = []

    for start in range(0, response_len, chunk_size):
        end = min(start + chunk_size, response_len)
        sub_logits = resp_logits[:, start:end, :].float() * inv_temp
        sub_targets = resp_targets[:, start:end]

        sub_log_probs = F.log_softmax(sub_logits, dim=-1)
        sub_sampled = torch.gather(sub_log_probs, dim=-1, index=sub_targets.unsqueeze(-1)).squeeze(-1)
        lp_chunks.append(sub_sampled)

        with torch.no_grad():
            sub_ent = -(sub_log_probs.exp() * sub_log_probs).sum(dim=-1)
        ent_chunks.append(sub_ent)

        if topk is not None and topk > 0:
            k = min(int(topk), sub_log_probs.shape[-1])
            tk_lp, tk_idx = torch.topk(sub_log_probs, k=k, dim=-1)
            tk_lp_chunks.append(tk_lp)
            tk_idx_chunks.append(tk_idx)

    res: Dict[str, torch.Tensor] = {
        "token_logprobs": torch.cat(lp_chunks, dim=1),
        "entropy": torch.cat(ent_chunks, dim=1),
    }
    if return_logits:
        res["logits"] = resp_logits
    if tk_lp_chunks:
        res["topk_logprobs"] = torch.cat(tk_lp_chunks, dim=1)
        res["topk_indices"] = torch.cat(tk_idx_chunks, dim=1)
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
    off_policy_fraction: float = 0.0,
    rng_seed: Optional[int] = None,
) -> RolloutBatch:
    """
    Generates on-policy student rollouts `y ~ pi_student(. | x)` (with optional GKD off-policy
    teacher trajectory mixing when `off_policy_fraction > 0` and `example.teacher_response` exists).
    Left-pads prompts so `response_ids` occupy a contiguous right block `(B, R)` for exact slicing.
    """
    import random
    import torch

    device = next(student_model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    expanded_examples: List[OPDExample] = []
    prompt_id_lists: List[List[int]] = []
    for ex in prompts:
        p_ids = apply_qwen_chat_template(
            tokenizer,
            ex.build_student_messages(),
            enable_thinking=enable_thinking,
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
            # Encode static teacher responses for GKD mixed off-policy step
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
            full_ids = torch.cat([prompt_tensor, response_ids], dim=1)
            full_attn = torch.cat([prompt_attn, loss_mask.long()], dim=1)
        else:
            gen_out = student_model.generate(
                input_ids=prompt_tensor,
                attention_mask=prompt_attn,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 1e-4),
                temperature=max(temperature, 1e-4),
                top_p=top_p,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            response_ids = gen_out[:, p_pad:]
            if response_ids.shape[1] == 0:
                response_ids = torch.full((bsz, 1), eos_id or pad_id, dtype=torch.long, device=device)
            r_len = response_ids.shape[1]

            # Build valid response loss_mask up to and including first EOS token
            loss_mask = torch.ones((bsz, r_len), dtype=torch.float32, device=device)
            if eos_id is not None:
                is_eos = response_ids == eos_id
                eos_cumsum = torch.cumsum(is_eos.long(), dim=1)
                # Keep tokens where cumulative EOS prior to current token is 0 (includes first EOS itself)
                prior_eos = torch.cat(
                    [torch.zeros((bsz, 1), dtype=torch.long, device=device), eos_cumsum[:, :-1]],
                    dim=1,
                )
                loss_mask = (prior_eos == 0).float()

            full_ids = torch.cat([prompt_tensor, response_ids], dim=1)
            full_attn = torch.cat([prompt_attn, loss_mask.long()], dim=1)

        beh_out = forward_response_logprobs(
            student_model,
            input_ids=full_ids,
            attention_mask=full_attn,
            response_len=r_len,
            temperature=temperature,
        )
        behavior_logprobs = beh_out["token_logprobs"].detach()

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
