from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from opd_lab.config import load_config
from opd_lab.data.converters import generate_synthetic_multidomain_examples
from opd_lab.data.sampler import DomainAwareBatchSampler


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_all_yaml_configs_parse_and_validate():
    yaml_files = sorted((REPO_ROOT / "configs").rglob("*.yaml"))
    assert len(yaml_files) >= 12
    for yf in yaml_files:
        cfg = load_config(yf)
        cfg.validate()


def test_cli_overrides_work_cleanly():
    cfg = load_config(
        REPO_ROOT / "configs" / "mopd" / "open_mopd_full.yaml",
        overrides=[
            "algorithm.discount_gamma=0.9",
            "algorithm.token_share_balancing=false",
            "train.total_steps=42",
        ],
    )
    assert cfg.algorithm.discount_gamma == 0.9
    assert cfg.algorithm.token_share_balancing is False
    assert cfg.train.total_steps == 42

    # Verify multiple `--override` CLI flags are all retained via `action="extend"`
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train.py"),
            "--config",
            str(REPO_ROOT / "configs" / "mopd" / "mopd_offtheshelf_qwen3.yaml"),
            "--override",
            "train.experiment_name=smoke_check_2x4090",
            "--override",
            "train.total_steps=5",
            "--validate-only",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "experiment=smoke_check_2x4090" in proc.stdout


def test_domain_sampler_adapts_to_length_and_gaps():
    examples = generate_synthetic_multidomain_examples(n_per_domain=20, seed=123)
    sampler = DomainAwareBatchSampler(
        examples=examples,
        domains=["math", "code", "if"],
        token_share_balancing=True,
        ema_decay=0.0,  # Immediate update for deterministic test
        seed=123,
    )
    # Suppose math/code generate 2000-token traces while IF generates 250-token responses
    sampler.update_domain_lengths({"math": 2000.0, "code": 2000.0, "if": 250.0})
    probs = sampler.current_prompt_probabilities()
    # Token-share balancing must sample significantly more IF prompts to equalize token share!
    assert probs["if"] > probs["math"] * 4.0

    # Now suppose IF gap closes to 0 while Math still has a huge 0.40 gap
    sampler.update_target_shares_from_gaps({"math": 0.40, "code": 0.20, "if": 0.001})
    assert sampler.dynamic_target_shares["math"] > sampler.dynamic_target_shares["if"] * 2.0
    batch = sampler.sample_batch(18)
    assert len(batch) == 18
