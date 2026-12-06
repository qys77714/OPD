from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Mapping, Optional

if TYPE_CHECKING:
    import torch


def merge_checkpoints_state_dicts(
    base_state: Mapping[str, "torch.Tensor"],
    specialist_states: List[Mapping[str, "torch.Tensor"]],
    weights: Optional[List[float]] = None,
    method: str = "task_arithmetic",
    scaling_lambda: float = 0.7,
    ties_density: float = 0.5,
) -> Dict[str, "torch.Tensor"]:
    """
    Parameter-space merging for:
      1. The `Param-Merge` baseline evaluated in the MOPD paper.
      2. The merged student initialization used by **CA-MOPD** (`method="task_arithmetic"`).

    Supported methods:
      - `linear`: Weighted average of specialist parameters.
      - `task_arithmetic`: base + scaling_lambda * sum_d w_d * (specialist_d - base).
      - `ties`: Trim top `ties_density` magnitude deltas, elect majority sign, disjoint average.
    """
    import torch

    n = len(specialist_states)
    if n == 0:
        raise ValueError("`specialist_states` cannot be empty.")

    raw_w = weights or [1.0 / n] * n
    w_sum = max(sum(raw_w), 1e-8)
    norm_w = [w / w_sum for w in raw_w]

    merged: Dict[str, torch.Tensor] = {}
    for key, base_param in base_state.items():
        orig_dtype = base_param.dtype
        if not base_param.is_floating_point():
            merged[key] = base_param.clone()
            continue

        b_fp32 = base_param.float()
        if method == "linear":
            acc = torch.zeros_like(b_fp32)
            for w, sd in zip(norm_w, specialist_states):
                acc.add_(sd[key].float(), alpha=w)
            merged[key] = acc.to(orig_dtype)

        elif method == "task_arithmetic":
            delta_acc = torch.zeros_like(b_fp32)
            for w, sd in zip(norm_w, specialist_states):
                delta_acc.add_(sd[key].float() - b_fp32, alpha=w)
            merged[key] = (b_fp32 + scaling_lambda * delta_acc).to(orig_dtype)

        elif method == "ties":
            deltas = []
            for w, sd in zip(norm_w, specialist_states):
                d = (sd[key].float() - b_fp32) * w
                if 0.0 < ties_density < 1.0 and d.numel() > 4:
                    k = max(1, int(d.numel() * ties_density))
                    thresh = torch.topk(d.abs().view(-1), k=k, largest=True).values.min()
                    d = torch.where(d.abs() >= thresh, d, torch.zeros_like(d))
                deltas.append(d)

            stacked = torch.stack(deltas, dim=0)  # (N, ...)
            elected_sign = torch.sign(stacked.sum(dim=0))
            agree_mask = (torch.sign(stacked) == elected_sign.unsqueeze(0)) & (elected_sign.unsqueeze(0) != 0)
            denom = agree_mask.float().sum(dim=0).clamp_min(1.0)
            disjoint_mean = (stacked * agree_mask.float()).sum(dim=0) / denom
            merged[key] = (b_fp32 + scaling_lambda * disjoint_mean).to(orig_dtype)

        else:
            raise ValueError(f"Unknown merge method '{method}'. Choose from: linear, task_arithmetic, ties.")

    return merged
