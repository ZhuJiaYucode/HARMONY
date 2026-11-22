from __future__ import annotations

import argparse
from pathlib import Path

from src.train.diagnostics import remove_strength_sweep


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", default="configs/fdcd_main_voclt_res50.yaml")
    parser.add_argument("--strengths", nargs="+", type=float, default=[0.0, 0.1, 0.3, 0.5, 1.0])
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    remove_strength_sweep.run(
        args.base_config,
        strengths=args.strengths,
        split=args.split,
        output=Path(args.output) if args.output else None,
    )


if __name__ == "__main__":
    main()
