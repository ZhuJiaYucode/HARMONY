from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.train.compare_runs import _load_metrics
from src.utils.io import save_json


def _metric(metrics: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = metrics.get(key)
    return default if value is None else float(value)


def select_best_run(
    baseline_run: str | Path,
    candidate_runs: list[str | Path],
    max_map_drop: float = 0.01,
    max_tail_drop: float = 0.01,
    output: str | Path = "runs/selection_adv.json",
) -> dict[str, Any]:
    baseline_metrics = _load_metrics(baseline_run)
    baseline_map = _metric(baseline_metrics, "mAP")
    baseline_tail = _metric(baseline_metrics, "tail_AP")
    candidates = []
    dependency_available = True

    for run in candidate_runs:
        metrics = _load_metrics(run)
        map_value = _metric(metrics, "mAP")
        tail_value = _metric(metrics, "tail_AP")
        allowed = map_value >= baseline_map - max_map_drop and tail_value >= baseline_tail - max_tail_drop
        dependency_fpr = metrics.get("dependency_FPR")
        if dependency_fpr is None:
            dependency_available = False
        candidates.append(
            {
                "run": str(run),
                "metrics": metrics,
                "allowed": allowed,
                "map_drop": baseline_map - map_value,
                "tail_drop": baseline_tail - tail_value,
                "dependency_FPR": None if dependency_fpr is None else float(dependency_fpr),
            }
        )

    allowed_candidates = [item for item in candidates if item["allowed"]]
    selection_pool = allowed_candidates if allowed_candidates else candidates

    if dependency_available and all(item["dependency_FPR"] is not None for item in selection_pool):
        best = min(selection_pool, key=lambda item: float(item["dependency_FPR"]))
        criterion = "lowest_dependency_FPR"
    else:
        print("warning: dependency_FPR missing; selecting highest mAP")
        best = max(selection_pool, key=lambda item: _metric(item["metrics"], "mAP"))
        criterion = "highest_mAP"

    result = {
        "baseline_run": str(baseline_run),
        "baseline_metrics": baseline_metrics,
        "max_map_drop": float(max_map_drop),
        "max_tail_drop": float(max_tail_drop),
        "criterion": criterion,
        "best_run": best["run"] if allowed_candidates else None,
        "best_metrics": best["metrics"] if allowed_candidates else None,
        "fallback_best_run": best["run"],
        "fallback_best_metrics": best["metrics"],
        "has_acceptable_best": bool(allowed_candidates),
        "candidates": candidates,
    }
    save_json(result, output)
    if allowed_candidates:
        print(f"best_run: {result['best_run']}")
    else:
        print("best_run: None")
        print("warning: no candidate satisfies mAP/tail drop limits; fallback trade-off candidate below")
        print(f"fallback_best_run: {result['fallback_best_run']}")
    print(
        "metrics: "
        f"mAP={_metric(best['metrics'], 'mAP'):.6f} "
        f"tail_AP={_metric(best['metrics'], 'tail_AP'):.6f} "
        f"dependency_FPR={best['metrics'].get('dependency_FPR')}"
    )
    print(f"saved: {output}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--candidate-runs", nargs="+", required=True)
    parser.add_argument("--max-map-drop", type=float, default=0.01)
    parser.add_argument("--max-tail-drop", type=float, default=0.01)
    parser.add_argument("--output", default="runs/selection_adv.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    select_best_run(
        baseline_run=args.baseline_run,
        candidate_runs=args.candidate_runs,
        max_map_drop=args.max_map_drop,
        max_tail_drop=args.max_tail_drop,
        output=args.output,
    )


if __name__ == "__main__":
    main()
