from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.train.diagnostics import (
    counterfactual_stability,
    dependency_fpr_pair,
    dependency_probe,
    generated_feature_stats,
    per_class_ap,
    rawdiff_vs_resdiff,
    remove_strength_sweep,
    summary,
)
from src.train.diagnostics.common import diagnostics_dir, load_cfg


STAGES = {
    "per_class_ap": per_class_ap.run,
    "dependency_probe": dependency_probe.run,
    "generated_stats": generated_feature_stats.run,
    "dependency_fpr": dependency_fpr_pair.run,
    "cf_stability": counterfactual_stability.run,
    "rawdiff_resdiff": rawdiff_vs_resdiff.run,
    "remove_strength": remove_strength_sweep.run,
}

SUMMARY_KEYS = {
    "generated_stats": "generated_feature_stats",
    "dependency_fpr": "dependency_fpr",
    "cf_stability": "counterfactual_stability",
}


def run(
    config: str | Path | dict[str, Any],
    split: str = "test",
    output: str | Path | None = None,
    run_all: bool = True,
    only: list[str] | None = None,
) -> dict[str, Any]:
    cfg = load_cfg(config)
    out_dir = diagnostics_dir(cfg, output)
    selected = list(STAGES) if run_all or not only else only
    summaries: dict[str, Any] = {}
    for name in selected:
        if name not in STAGES:
            raise ValueError(f"Unknown diagnostic stage: {name}")
        print(f"diagnostic running: {name}")
        summary_key = SUMMARY_KEYS.get(name, name)
        if name in {"generated_stats", "rawdiff_resdiff"}:
            summaries[summary_key] = STAGES[name](cfg, output=out_dir)
        else:
            summaries[summary_key] = STAGES[name](cfg, split=split, output=out_dir)
        print(f"diagnostic done: {name}")
    final = summary.run(cfg, output=out_dir, stage_summaries=summaries)
    print(f"diagnostics written: {out_dir}")
    return final


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/fdcd_main_voclt_res50.yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", default=None)
    parser.add_argument("--run-all", action="store_true")
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        choices=list(STAGES),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config, split=args.split, output=args.output, run_all=args.run_all or args.only is None, only=args.only)


if __name__ == "__main__":
    main()
