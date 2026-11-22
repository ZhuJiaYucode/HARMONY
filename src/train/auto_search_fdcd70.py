from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.utils.config import deep_update, get_section, load_config
from src.utils.io import ensure_dir, save_json


SUCCESS_CRITERIA = {
    "mAP": 0.7000,
    "tail_AP": 0.5500,
    "dependency_FPR_max": 0.1000,
    "drop_raw_to_clean": 0.0500,
    "generated_var_ratio_min": 0.5000,
    "generated_var_ratio_max": 2.0000,
    "generated_norm_gap_max": 3.0000,
}

UNHEALTHY_CRITERIA = {
    "mAP_min": 0.5800,
    "tail_AP_min": 0.5000,
    "dependency_FPR_max": 0.1500,
    "drop_raw_to_clean_min": 0.0200,
    "generated_var_ratio_max": 4.0000,
    "generated_norm_gap_max": 6.0000,
}


def _set_nested(cfg: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    current = cfg
    for key in path[:-1]:
        current = current.setdefault(key, {})
    current[path[-1]] = value


def _candidate_overrides() -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for remove_strength in (0.1, 0.3, 0.5):
        for lambda_orth in (0.005, 0.01, 0.02):
            for lambda_adv in (0.0005, 0.001, 0.002):
                for sanitizer_scale in (0.03, 0.05, 0.1):
                    candidates.append(
                        {
                            "decomposition": {"remove_strength": remove_strength},
                            "cleaner": {
                                "lambda_orth": lambda_orth,
                                "lambda_adv": lambda_adv,
                                "sanitizer_scale": sanitizer_scale,
                            },
                        }
                    )
    for gen_per in (50, 100, 200):
        for lambda_gen in (0.1, 0.2, 0.3):
            candidates.append({"diffusion": {"gen_per_tail_class": gen_per}, "fdcd_head": {"lambda_gen": lambda_gen}})
    for gate_eps in (0.05, 0.1, 0.2):
        for lambda_target in (0.05, 0.1, 0.2):
            candidates.append({"fdcd_head": {"gate_eps": gate_eps, "lambda_target": lambda_target, "loss_type": "bce"}})
            candidates.append(
                {
                    "fdcd_head": {
                        "gate_eps": gate_eps,
                        "lambda_target": lambda_target,
                        "loss_type": "asl",
                        "asl_gamma_neg": 4.0,
                        "asl_gamma_pos": 0.0,
                        "asl_clip": 0.05,
                    }
                }
            )
    return candidates


def _write_yaml(path: Path, cfg: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)


def _run_logged(command: list[str], cwd: Path, stdout_path: Path, stderr_path: Path) -> int:
    ensure_dir(stdout_path.parent)
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        process = subprocess.run(command, cwd=str(cwd), stdout=stdout, stderr=stderr, text=True)
    return int(process.returncode)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _metrics(run_dir: Path) -> dict[str, Any]:
    eval_metrics = _load_json(run_dir / "logs" / "eval_metrics.json")
    diag = _load_json(run_dir / "diagnostics" / "diagnostics_summary.json")
    probe = diag.get("dependency_probe", {})
    gen = diag.get("generated_feature_stats", {})
    return {
        "mAP": float(eval_metrics.get("mAP", 0.0) or 0.0),
        "head_AP": float(eval_metrics.get("head_AP", 0.0) or 0.0),
        "medium_AP": float(eval_metrics.get("medium_AP", 0.0) or 0.0),
        "tail_AP": float(eval_metrics.get("tail_AP", 0.0) or 0.0),
        "dependency_FPR": float(eval_metrics.get("dependency_FPR", 1.0) or 1.0),
        "drop_raw_to_clean": float(probe.get("mean_drop_raw_to_clean", 0.0) or 0.0),
        "generated_var_ratio": float(gen.get("mean_var_ratio", 0.0) or 0.0),
        "generated_norm_gap": float(gen.get("mean_norm_gap", 999.0) or 999.0),
        "diagnosed_bottleneck": ", ".join(diag.get("suggested_bottleneck", [])),
    }


def meets_success(values: dict[str, Any]) -> bool:
    return (
        float(values.get("mAP", 0.0)) >= SUCCESS_CRITERIA["mAP"]
        and float(values.get("tail_AP", 0.0)) >= SUCCESS_CRITERIA["tail_AP"]
        and float(values.get("dependency_FPR", 1.0)) <= SUCCESS_CRITERIA["dependency_FPR_max"]
        and float(values.get("drop_raw_to_clean", 0.0)) >= SUCCESS_CRITERIA["drop_raw_to_clean"]
        and SUCCESS_CRITERIA["generated_var_ratio_min"]
        <= float(values.get("generated_var_ratio", 0.0))
        <= SUCCESS_CRITERIA["generated_var_ratio_max"]
        and float(values.get("generated_norm_gap", 999.0)) <= SUCCESS_CRITERIA["generated_norm_gap_max"]
    )


def unhealthy_reason(values: dict[str, Any]) -> str | None:
    if float(values.get("mAP", 0.0)) < UNHEALTHY_CRITERIA["mAP_min"]:
        return "mAP below unhealthy threshold"
    if float(values.get("tail_AP", 0.0)) < UNHEALTHY_CRITERIA["tail_AP_min"]:
        return "tail_AP below unhealthy threshold"
    if float(values.get("dependency_FPR", 1.0)) > UNHEALTHY_CRITERIA["dependency_FPR_max"]:
        return "dependency_FPR above unhealthy threshold"
    if float(values.get("drop_raw_to_clean", 0.0)) < UNHEALTHY_CRITERIA["drop_raw_to_clean_min"]:
        return "drop_raw_to_clean below unhealthy threshold"
    if float(values.get("generated_var_ratio", 0.0)) > UNHEALTHY_CRITERIA["generated_var_ratio_max"]:
        return "generated_var_ratio above unhealthy threshold"
    if float(values.get("generated_norm_gap", 999.0)) > UNHEALTHY_CRITERIA["generated_norm_gap_max"]:
        return "generated_norm_gap above unhealthy threshold"
    return None


def _cleanup_heavy_artifacts(run_dir: Path) -> None:
    keep_names = {
        "config.yaml",
        "live_stdout.log",
        "live_stderr.log",
        "live_status.txt",
        "diagnostics_stdout.log",
        "diagnostics_stderr.log",
        "run_status.json",
    }
    for child in run_dir.iterdir() if run_dir.exists() else []:
        if child.name in keep_names:
            continue
        if child.name in {"features", "checkpoints"} and child.is_dir():
            for path in child.rglob("*"):
                if path.is_file():
                    path.unlink(missing_ok=True)
            for path in sorted(child.rglob("*"), key=lambda p: len(p.parts), reverse=True):
                if path.is_dir():
                    path.rmdir()
            child.rmdir()


def _assert_allowed(cfg: dict[str, Any]) -> None:
    dataset = get_section(cfg, "dataset")
    target = get_section(cfg, "target")
    if not bool(dataset.get("use_voc_lt", False)):
        raise ValueError("auto search refuses configs with dataset.use_voc_lt != true")
    if bool(target.get("forbid_full_voc", True)) and not bool(dataset.get("use_nc_voclt", False)):
        raise ValueError("auto search expects strict VOC-LT/NC split, got use_nc_voclt != true")
    if bool(target.get("forbid_ensemble", True)) is False:
        raise ValueError("target.forbid_ensemble must remain true")


def run(
    base_config: str | Path,
    max_runs: int | None = None,
    search_root: str | Path = "runs/fdcd_auto_search",
    rerun_failed: bool = False,
) -> dict[str, Any]:
    cwd = Path.cwd()
    root = ensure_dir(search_root)
    base_cfg = load_config(base_config)
    _assert_allowed(base_cfg)
    candidates = _candidate_overrides()
    if max_runs is not None:
        candidates = candidates[: max(0, int(max_runs))]
    rows = []
    best: dict[str, Any] | None = None
    command_template = [sys.executable, "-m", "src.train.run_all", "--resume", "--config"]
    for idx, override in enumerate(candidates, start=1):
        run_id = f"run_{idx:03d}"
        run_dir = root / run_id
        existing_status = run_dir / "run_status.json"
        if existing_status.exists():
            row = _load_json(existing_status)
            if row and not (rerun_failed and row.get("status") == "failed"):
                print(
                    "[AUTO] skip existing "
                    f"{run_id} status={row.get('status')} "
                    f"mAP={float(row.get('mAP', 0.0)):.6f} "
                    f"tail_AP={float(row.get('tail_AP', 0.0)):.6f} "
                    f"depFPR={float(row.get('dependency_FPR', 1.0)):.6f} "
                    f"dropClean={float(row.get('drop_raw_to_clean', 0.0)):.6f}"
                )
                rows.append(row)
                if best is None or float(row.get("mAP", 0.0)) > float(best.get("mAP", 0.0)):
                    best = row
                if row.get("status") != "failed" and meets_success(row):
                    success = {
                        "status": "SUCCESS",
                        "best_run_dir": str(run_dir),
                        "best_config": row.get("config_path"),
                        "mAP": row.get("mAP"),
                        "head_AP": row.get("head_AP"),
                        "medium_AP": row.get("medium_AP"),
                        "tail_AP": row.get("tail_AP"),
                        "dependency_FPR": row.get("dependency_FPR"),
                        "drop_raw_to_clean": row.get("drop_raw_to_clean"),
                        "generated_var_ratio": row.get("generated_var_ratio"),
                        "generated_norm_gap": row.get("generated_norm_gap"),
                        "use_voc_lt": True,
                        "ensemble": False,
                        "metric_type": "regular_mAP",
                        "command": "existing completed run",
                        "timestamp": datetime.now().isoformat(),
                    }
                    save_json(success, root / "SUCCESS.json")
                    _write_summary_csv(root / "auto_search_summary.csv", rows)
                    return success
                _cleanup_heavy_artifacts(run_dir)
                continue
            if row and rerun_failed and row.get("status") == "failed":
                print(f"[AUTO] rerun failed {run_id} previous_reason={row.get('reason', '')}")
                _cleanup_heavy_artifacts(run_dir)
        cfg = deep_update(base_cfg, override)
        cfg["output_dir"] = str(run_dir)
        cfg.setdefault("cache", {})
        if not cfg["cache"].get("source_output_dir"):
            cfg["cache"]["source_output_dir"] = "runs/voc_4gb_fdcd60_lt_resnet50"
        config_path = run_dir / "config.yaml"
        _write_yaml(config_path, cfg)
        _assert_allowed(cfg)
        print(f"[AUTO] start {run_id} config={config_path}")
        status_path = run_dir / "live_status.txt"
        status_path.write_text(f"started at {datetime.now().isoformat()}\n", encoding="utf-8")
        train_cmd = command_template + [str(config_path)]
        exit_code = _run_logged(train_cmd, cwd, run_dir / "live_stdout.log", run_dir / "live_stderr.log")
        diag_cmd = [
            sys.executable,
            "-m",
            "src.train.run_diagnostics",
            "--config",
            str(config_path),
            "--output",
            str(run_dir / "diagnostics"),
            "--run-all",
        ]
        diag_exit = 999
        if exit_code == 0:
            diag_exit = _run_logged(diag_cmd, cwd, run_dir / "diagnostics_stdout.log", run_dir / "diagnostics_stderr.log")
        values = _metrics(run_dir)
        reason = "ok"
        status = "complete"
        if exit_code != 0:
            status = "failed"
            reason = f"train exit code {exit_code}"
        elif diag_exit != 0:
            status = "failed"
            reason = f"diagnostics exit code {diag_exit}"
        else:
            unhealthy = unhealthy_reason(values)
            if unhealthy:
                status = "unhealthy"
                reason = unhealthy
        row = {
            "run_id": run_id,
            **values,
            "config_path": str(config_path),
            "status": status,
            "reason": reason,
        }
        rows.append(row)
        save_json(row, run_dir / "run_status.json")
        if status in {"unhealthy", "failed", "complete"} and not meets_success(row):
            _cleanup_heavy_artifacts(run_dir)
        print(
            "[AUTO] result "
            f"{run_id} status={status} reason={reason} "
            f"mAP={row['mAP']:.6f} tail_AP={row['tail_AP']:.6f} "
            f"depFPR={row['dependency_FPR']:.6f} "
            f"dropClean={row['drop_raw_to_clean']:.6f} "
            f"genVar={row['generated_var_ratio']:.6f} "
            f"normGap={row['generated_norm_gap']:.6f}"
        )
        status_path.write_text(
            f"started at {datetime.now().isoformat()}\nexit_code={exit_code}\ndiagnostics_exit_code={diag_exit}\nstatus={status}\n",
            encoding="utf-8",
        )
        if best is None or row["mAP"] > best["mAP"]:
            best = row
        if status != "failed" and meets_success(row):
            success = {
                "status": "SUCCESS",
                "best_run_dir": str(run_dir),
                "best_config": str(config_path),
                "mAP": row["mAP"],
                "head_AP": row["head_AP"],
                "medium_AP": row["medium_AP"],
                "tail_AP": row["tail_AP"],
                "dependency_FPR": row["dependency_FPR"],
                "drop_raw_to_clean": row["drop_raw_to_clean"],
                "generated_var_ratio": row["generated_var_ratio"],
                "generated_norm_gap": row["generated_norm_gap"],
                "use_voc_lt": True,
                "ensemble": False,
                "metric_type": "regular_mAP",
                "command": " ".join(train_cmd),
                "timestamp": datetime.now().isoformat(),
            }
            save_json(success, root / "SUCCESS.json")
            _write_summary_csv(root / "auto_search_summary.csv", rows)
            return success
    _write_summary_csv(root / "auto_search_summary.csv", rows)
    best = best or {"mAP": 0.0, "run_id": None, "config_path": None, "diagnosed_bottleneck": "no completed runs"}
    failed = {
        "status": "FAILED",
        "best_mAP": best.get("mAP", 0.0),
        "best_run_dir": str(root / str(best.get("run_id", ""))),
        "best_config": best.get("config_path"),
        "reason_not_reached": "strong success criteria were not all met",
        "diagnosed_bottleneck": best.get("diagnosed_bottleneck", ""),
        "next_recommended_backbone": "Swin/ViT or stronger ResNet if 4GB budget allows via frozen features",
    }
    save_json(failed, root / "FAILED.json")
    return failed


def _write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    fields = [
        "run_id",
        "mAP",
        "head_AP",
        "medium_AP",
        "tail_AP",
        "dependency_FPR",
        "drop_raw_to_clean",
        "generated_norm_gap",
        "generated_var_ratio",
        "config_path",
        "status",
        "reason",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", default="configs/fdcd_main_cleanres_voclt_res50.yaml")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--search-root", default="runs/fdcd_auto_search")
    parser.add_argument("--rerun-failed", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run(
        args.base_config,
        max_runs=args.max_runs,
        search_root=args.search_root,
        rerun_failed=args.rerun_failed,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
