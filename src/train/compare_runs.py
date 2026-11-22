from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


FIELDS = ["mAP", "head_AP", "medium_AP", "tail_AP", "CP", "CR", "CF1", "OP", "OR", "OF1", "dependency_FPR"]


def _load_metrics(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    fdcd = root / "logs" / "fdcd_metrics.json"
    eval_metrics = root / "logs" / "eval_metrics.json"
    cached = root / "logs" / "cached_baseline_metrics.json"
    if fdcd.exists():
        data = json.load(open(fdcd, encoding="utf-8"))
        return data.get("test", data)
    if eval_metrics.exists():
        return json.load(open(eval_metrics, encoding="utf-8"))
    if cached.exists():
        return json.load(open(cached, encoding="utf-8"))
    raise FileNotFoundError(f"No metrics json found in {root / 'logs'}")


def format_table(runs: list[str | Path], fields: list[str] | None = None) -> str:
    fields = fields or FIELDS
    rows = []
    for run in runs:
        metrics = _load_metrics(run)
        row = [Path(run).name]
        for field in fields:
            value = metrics.get(field)
            row.append("" if value is None else f"{float(value):.6f}")
        rows.append(row)

    headers = ["run_name", *fields]
    widths = [len(header) for header in headers]
    for row in rows:
        widths = [max(width, len(cell)) for width, cell in zip(widths, row)]
    lines = []
    lines.append(" | ".join(cell.ljust(width) for cell, width in zip(headers, widths)))
    lines.append("-+-".join("-" * width for width in widths))
    for row in rows:
        lines.append(" | ".join(cell.ljust(width) for cell, width in zip(row, widths)))
    return "\n".join(lines)


def run(runs: list[str], fields: list[str] | None = None) -> str:
    table = format_table(runs, fields=fields)
    print(table)
    return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--fields", nargs="+", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.runs, fields=args.fields)


if __name__ == "__main__":
    main()
