from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


VALID_ALGORITHMS = {
    "off_policy_sft",
    "grpo_rlvr",
    "opd_pg_reverse_kl",
    "opd_logit_kl",
    "opd_hybrid_rlvr",
    "opsd",
    "dapd",
    "mopd_naive",
    "open_mopd",
    "dn_mopd",
    "ca_mopd",
}

VALID_DIVERGENCES = {"reverse_kl", "forward_kl", "jsd"}
VALID_TEACHER_BACKENDS = {"local_hf", "remote_vllm", "self_privileged"}


@dataclass
class TeacherSpec:
    domain: str
    model_name_or_path: str
    backend: str = "local_hf"  # local_hf | remote_vllm | self_privileged
    device: Optional[str] = None  # e.g., "cuda:1", "cpu_offload:cuda:1", or None (auto)
    quantization: Optional[str] = None  # None | "8bit" | "4bit" (via bitsandbytes to keep all teachers resident in 24GB!)
    enable_thinking: Optional[bool] = None  # Qwen3 /think vs /no_think template flag
    api_base: Optional[str] = None  # For remote_vllm backend (e.g., http://localhost:8001/v1)
    api_key: str = "EMPTY"
    temperature: float = 1.0


@dataclass
class ModelConfig:
    student_model_name_or_path: str = "Qwen/Qwen3-4B-Base"
    tokenizer_name_or_path: Optional[str] = None
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"  # flash_attention_2 | sdpa | eager
    gradient_checkpointing: bool = True
    enable_thinking: Optional[bool] = True  # Student Qwen3 chat template thinking switch
    use_lora: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    teachers: Dict[str, TeacherSpec] = field(default_factory=dict)


@dataclass
class DataConfig:
    train_path: str = "data/processed/train_mixed.jsonl"
    eval_path: str = "data/processed/eval_mixed.jsonl"
    domains: List[str] = field(default_factory=lambda: ["math", "code", "if"])
    domain_weights: Dict[str, float] = field(
        default_factory=lambda: {"math": 1.0, "code": 1.0, "if": 1.0}
    )
    max_prompt_length: int = 1024
    max_new_tokens: int = 2048
    eval_max_new_tokens: int = 3072  # Longer cap during eval so <think> chains finish cleanly
    rollout_prompts_per_step: int = 16
    group_size: int = 4  # Number of rollouts per prompt (G in GRPO / multi-sample OPD)
    max_eval_samples: Optional[int] = None  # Optional cap on periodic validation samples


@dataclass
class AlgorithmConfig:
    name: str = "opd_pg_reverse_kl"

    # --- Token-level Logit OPD / GKD settings ---
    divergence_mode: str = "reverse_kl"  # reverse_kl | forward_kl | jsd
    jsd_beta: float = 0.5  # GKD generalized JSD interpolation factor in (0, 1)
    on_policy_fraction: float = 1.0  # GKD lambda: 1.0 = pure on-policy, 0.0 = pure off-policy
    topk_logits: Optional[int] = 64  # Top-K vocabulary truncation (None = full vocabulary)
    distill_temperature: float = 1.0

    # --- TIP (Token-Importance-Aware OPD) settings ---
    tip_keep_ratio: float = 1.0  # < 1.0 masks low-importance tokens (e.g., 0.25 keeps top 25%)
    tip_metric: str = "abs_logprob_gap"  # abs_logprob_gap | student_entropy | teacher_entropy

    # --- Policy-Gradient Advantage OPD / GRPO settings ---
    discount_gamma: float = 0.0  # 0.0 = immediate per-token reverse KL (Thinking Machines / MOPD)
    ppo_clip_eps: float = 0.20
    ppo_clip_high: float = 0.28  # DAPO Clip-Higher upper bound to prevent entropy collapse
    inner_ppo_epochs: int = 1  # > 1 enables multi-minibatch reuse (tests staleness vs refresh)
    kl_anchor_coef: float = 0.0  # Optional KL penalty toward initial student reference
    token_advantage_clip: float = 5.0  # Bound token-level OPD rewards before the policy update
    max_sample_weight: float = 10.0  # Bound the product of domain reweighting factors

    # --- Hybrid RLVR + OPD settings ---
    rlvr_weight: float = 1.0
    opd_weight: float = 1.0

    # --- OPSD & DAPD (Self-Distillation & Dual-Anchored Policy Distillation) ---
    dapd_anchor_alpha: float = 0.5  # Strength of unconditioned anchor subtraction
    dapd_leakage_threshold: float = 2.5  # Max allowed privileged-vs-unconditioned nats jump

    # --- MOPD / Open-MOPD / DN-MOPD / CA-MOPD switches ---
    token_share_balancing: bool = False  # Open-MOPD Fix 1: equalize active gradient token budget
    gap_aware_budget: bool = False  # Open-MOPD Fix 2: allocate budget toward lagging domains
    gap_temperature: float = 1.0
    student_reward_refresh: bool = False  # Open-MOPD Fix 3: refresh log pi_student on inner steps
    domain_advantage_norm: bool = False  # DN-MOPD: normalize advantages per domain EMA std
    capability_aware_scaling: bool = False  # CA-MOPD: scale supervision by verifier capability gap
    min_domain_scale: float = 0.05  # Floor scale in CA-MOPD so mastered domains don't drift
    teacher_reference_scores: Dict[str, float] = field(
        default_factory=lambda: {"math": 0.80, "code": 0.65, "if": 0.82}
    )
    base_reference_scores: Dict[str, float] = field(
        default_factory=lambda: {"math": 0.45, "code": 0.35, "if": 0.50}
    )

    def validate(self) -> None:
        if self.name not in VALID_ALGORITHMS:
            raise ValueError(
                f"Unknown algorithm '{self.name}'. Valid options: {sorted(VALID_ALGORITHMS)}"
            )
        if self.divergence_mode not in VALID_DIVERGENCES:
            raise ValueError(
                f"Unknown divergence_mode '{self.divergence_mode}'. Valid: {sorted(VALID_DIVERGENCES)}"
            )
        if not (0.0 < self.tip_keep_ratio <= 1.0):
            raise ValueError(f"tip_keep_ratio must be in (0, 1], got {self.tip_keep_ratio}")
        if not (0.0 <= self.discount_gamma <= 1.0):
            raise ValueError(f"discount_gamma must be in [0, 1], got {self.discount_gamma}")
        if not (0.0 <= self.on_policy_fraction <= 1.0):
            raise ValueError(
                f"on_policy_fraction must be in [0, 1], got {self.on_policy_fraction}"
            )
        if self.token_advantage_clip <= 0.0:
            raise ValueError("token_advantage_clip must be positive")
        if self.max_sample_weight <= 0.0:
            raise ValueError("max_sample_weight must be positive")


@dataclass
class TrainConfig:
    experiment_name: str = "qwen3_4b_opd_exp"
    output_dir: str = "outputs/qwen3_4b_opd_exp"
    seed: int = 42
    optimizer_type: str = "adamw"  # adamw | adamw_8bit (via bitsandbytes for 24GB GPUs)
    learning_rate: float = 5.0e-6
    weight_decay: float = 0.01
    warmup_steps: int = 20
    total_steps: int = 300
    micro_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0
    rollout_backend: str = "hf"  # hf | vllm
    temperature: float = 1.0
    top_p: float = 0.95
    log_every: int = 5
    eval_every: int = 50
    save_every: int = 100
    probe_disagreement_every: int = 25  # 0 disables cross-teacher KL disagreement diagnostic
    use_wandb: bool = False
    wandb_project: str = "opd-lab-qwen3-4b"


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> None:
        self.algorithm.validate()
        for domain, spec in self.model.teachers.items():
            if spec.backend not in VALID_TEACHER_BACKENDS:
                raise ValueError(
                    f"Teacher '{domain}' has invalid backend '{spec.backend}'. "
                    f"Valid: {sorted(VALID_TEACHER_BACKENDS)}"
                )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _parse_scalar(val: str) -> Any:
    low = val.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("none", "null"):
        return None
    try:
        if "." in val or "e" in low:
            return float(val)
        return int(val)
    except ValueError:
        return val


def _apply_dotted_override(raw: Dict[str, Any], key_path: str, value_str: str) -> None:
    parts = key_path.split(".")
    cur = raw
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = _parse_scalar(value_str)


def _build_experiment_config(raw: Dict[str, Any]) -> ExperimentConfig:
    raw = copy.deepcopy(raw)
    model_raw = raw.get("model", {})
    teachers_raw = model_raw.pop("teachers", {}) or {}
    teachers: Dict[str, TeacherSpec] = {}
    for domain, t_dict in teachers_raw.items():
        if isinstance(t_dict, TeacherSpec):
            teachers[domain] = t_dict
        else:
            t_copy = dict(t_dict)
            t_copy.setdefault("domain", domain)
            teachers[domain] = TeacherSpec(**t_copy)
    model_cfg = ModelConfig(**model_raw, teachers=teachers)
    data_cfg = DataConfig(**raw.get("data", {}))
    algo_cfg = AlgorithmConfig(**raw.get("algorithm", {}))
    train_cfg = TrainConfig(**raw.get("train", {}))
    cfg = ExperimentConfig(
        model=model_cfg,
        data=data_cfg,
        algorithm=algo_cfg,
        train=train_cfg,
    )
    cfg.validate()
    return cfg


def resolve_model_path(model_name_or_path: str, downloads_dir: str = "downloads/models") -> str:
    """
    Automatically maps HuggingFace repo IDs like 'Qwen/Qwen3-4B' to local
    'downloads/models/Qwen3-4B' if downloaded via `scripts/download_assets.py`.
    """
    direct = Path(model_name_or_path)
    if direct.exists():
        return str(direct)
    local_candidate = Path(downloads_dir) / model_name_or_path.split("/")[-1]
    if local_candidate.exists():
        return str(local_candidate)
    return model_name_or_path


def load_config(
    yaml_path: str | Path,
    overrides: Optional[List[str]] = None,
) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file with optional 'a.b.c=val' CLI overrides."""
    path = Path(yaml_path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if overrides:
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"Invalid override '{item}', expected 'section.key=value'")
            k, v = item.split("=", 1)
            _apply_dotted_override(raw, k.strip(), v.strip())

    return _build_experiment_config(raw)
