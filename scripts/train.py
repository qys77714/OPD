#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opd_lab.env_setup import configure_local_caches

configure_local_caches()

from opd_lab.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified OPD / MOPD / Open-MOPD / CA-MOPD / OPSD / RLVR Training CLI."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment YAML file under configs/.",
    )
    parser.add_argument(
        "--override",
        nargs="+",
        action="extend",
        default=[],
        help="Optional dotted overrides, e.g. --override train.total_steps=5 --override train.log_every=1",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Parse and validate YAML + CLI overrides without loading GPU models.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    print(f"[Config Loaded] experiment={cfg.train.experiment_name} | algorithm={cfg.algorithm.name}")
    if args.validate_only:
        print("[Validate Only] Configuration is valid.")
        return

    from opd_lab.trainer import OPDExperimentTrainer

    trainer = OPDExperimentTrainer(cfg)
    trainer.train()


if __name__ == "__main__":
    main()
