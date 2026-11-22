from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.train import cache_diffusion_scores, cache_features, cache_lad_features, evaluate, train_baseline, train_lad_head
from src.train.common import feature_source_dirs, output_dirs
from src.utils.config import get_section, load_config


def _exists(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _missing(paths: list[Path]) -> list[Path]:
    return [path for path in paths if not _exists(path)]


def _print_missing(stage: str, paths: list[Path]) -> None:
    missing = _missing(paths)
    if missing:
        joined = ", ".join(str(path) for path in missing)
        print(f"{stage} missing output: {joined}")


def _select_baseline_path(dirs: dict[str, Path]) -> Path:
    baseline_latest = dirs["checkpoints"] / "baseline.pt"
    baseline_best = dirs["checkpoints"] / "baseline_best.pt"
    return baseline_best if _exists(baseline_best) else baseline_latest


def _print_stage(stage: str, cfg: dict[str, Any], checkpoint_path: Path | None = None) -> None:
    print(f"[LAD-MLC] stage={stage}")
    print(f"[LAD-MLC] device={cfg.get('device', 'auto')}")
    for section_name in ("train_baseline", "cache", "diffusion_features", "diffusion_score", "lad_head"):
        section = get_section(cfg, section_name)
        if "batch_size" in section:
            print(f"[LAD-MLC] batch size={section.get('batch_size')} ({section_name})")
    dataset_cfg = get_section(cfg, "dataset")
    if dataset_cfg:
        print(
            "[LAD-MLC] dataset size="
            f"train_limit={dataset_cfg.get('limit_train', 'all')}, "
            f"val_limit={dataset_cfg.get('limit_val', 'all')}, "
            f"test_limit={dataset_cfg.get('limit_test', 'all')}"
        )
    if checkpoint_path is not None:
        print(f"[LAD-MLC] checkpoint path={checkpoint_path}")


def run(
    config: str | dict[str, Any],
    synthetic: bool = False,
    resume: bool = False,
    skip_baseline: bool = False,
    skip_cache: bool = False,
    skip_diffusion: bool = False,
    skip_score: bool = False,
    skip_head: bool = False,
    skip_eval: bool = False,
    nc_project_path: str | None = None,
    use_nc_voclt: bool | None = None,
) -> dict[str, Any]:
    cfg = load_config(config)
    cfg["method"] = str(cfg.get("method", "lad_mlc"))
    cfg.setdefault("dataset", {})
    if nc_project_path is not None:
        cfg["dataset"]["nc_project_path"] = nc_project_path
    if use_nc_voclt is not None:
        cfg["dataset"]["use_nc_voclt"] = use_nc_voclt
    dirs = output_dirs(cfg)
    baseline_lookup_dirs = feature_source_dirs(cfg) if get_section(cfg, "cache").get("source_output_dir") else dirs
    results: dict[str, Any] = {}

    baseline_path = _select_baseline_path(baseline_lookup_dirs)
    baseline_outputs = [baseline_path]
    baseline_done_outputs = (
        [baseline_lookup_dirs["logs"] / "baseline_metrics.json"]
        if bool(get_section(cfg, "train_baseline").get("resume_from_latest", False))
        else baseline_outputs
    )
    if skip_baseline:
        _print_missing("baseline", baseline_outputs)
        print(f"baseline skipped, using: {baseline_path}")
        results["baseline"] = {"checkpoint": baseline_path, "skipped": True}
    elif resume and not _missing(baseline_done_outputs):
        baseline_path = _select_baseline_path(baseline_lookup_dirs)
        print(f"baseline skipped, using: {baseline_path}")
        results["baseline"] = {"checkpoint": baseline_path, "skipped": True}
    else:
        if resume:
            _print_missing("baseline", baseline_done_outputs)
        print("baseline running")
        _print_stage("train_baseline", cfg, baseline_path)
        results["baseline"] = train_baseline.run(cfg, synthetic=synthetic)

    cache_lookup_dirs = feature_source_dirs(cfg) if get_section(cfg, "cache").get("source_output_dir") else dirs
    cache_outputs = [cache_lookup_dirs["features"] / f"features_{split}.pt" for split in ("train", "val", "test")]
    if skip_cache:
        _print_missing("visual feature cache", cache_outputs)
        print("visual feature cache skipped")
        results["cache"] = {"skipped": True, "outputs": cache_outputs}
    elif resume and not _missing(cache_outputs):
        print("visual feature cache skipped")
        results["cache"] = {"skipped": True, "outputs": cache_outputs}
    else:
        if resume:
            _print_missing("visual feature cache", cache_outputs)
        print("visual feature cache running")
        _print_stage("cache_features", cfg, cache_outputs[0])
        results["cache"] = cache_features.run(cfg, ckpt=results["baseline"]["checkpoint"], synthetic=synthetic)

    lad_feature_outputs = [dirs["features"] / f"lad_diffusion_features_{split}.pt" for split in ("train", "val", "test")]
    if not bool(get_section(cfg, "diffusion_features").get("enabled", True)):
        print("LAD diffusion feature cache skipped: disabled")
        results["lad_diffusion_features"] = {"skipped": True}
    elif skip_diffusion:
        _print_missing("LAD diffusion feature cache", lad_feature_outputs)
        print("LAD diffusion feature cache skipped")
        results["lad_diffusion_features"] = {"skipped": True, "outputs": lad_feature_outputs}
    elif resume and not _missing(lad_feature_outputs):
        print("LAD diffusion feature cache skipped")
        results["lad_diffusion_features"] = {"skipped": True, "outputs": lad_feature_outputs}
    else:
        if resume:
            _print_missing("LAD diffusion feature cache", lad_feature_outputs)
        print("LAD diffusion feature cache running")
        _print_stage("cache_lad_features", cfg, lad_feature_outputs[0])
        results["lad_diffusion_features"] = cache_lad_features.run(cfg, synthetic=synthetic)

    score_outputs = [dirs["features"] / f"diffusion_scores_{split}.pt" for split in ("train", "val", "test")]
    if not bool(get_section(cfg, "diffusion_score").get("enabled", False)):
        print("diffusion evidence score cache skipped: disabled")
        results["diffusion_scores"] = {"skipped": True}
    elif skip_score:
        _print_missing("diffusion evidence score cache", score_outputs)
        print("diffusion evidence score cache skipped")
        results["diffusion_scores"] = {"skipped": True, "outputs": score_outputs}
    elif resume and not _missing(score_outputs):
        print("diffusion evidence score cache skipped")
        results["diffusion_scores"] = {"skipped": True, "outputs": score_outputs}
    else:
        if resume:
            _print_missing("diffusion evidence score cache", score_outputs)
        print("diffusion evidence score cache running")
        _print_stage("cache_diffusion_scores", cfg, score_outputs[0])
        results["diffusion_scores"] = cache_diffusion_scores.run(cfg, synthetic=synthetic)

    head_outputs = [dirs["checkpoints"] / "lad_head.pt"]
    head_path = head_outputs[0]
    if skip_head:
        _print_missing("LAD head", head_outputs)
        print(f"LAD head skipped: {head_path}")
        results["lad_head"] = {"checkpoint": head_path, "skipped": True}
    elif resume and not _missing(head_outputs):
        print(f"LAD head skipped: {head_path}")
        results["lad_head"] = {"checkpoint": head_path, "skipped": True}
    else:
        if resume:
            _print_missing("LAD head", head_outputs)
        print("LAD head running")
        _print_stage("train_lad_head", cfg, head_path)
        results["lad_head"] = train_lad_head.run(cfg)

    eval_outputs = [dirs["logs"] / "eval_metrics.json"]
    eval_path = eval_outputs[0]
    if skip_eval:
        _print_missing("eval", eval_outputs)
        print(f"eval skipped: {eval_path}")
        results["eval"] = {"skipped": True, "path": eval_path}
    elif resume and not _missing(eval_outputs):
        print(f"eval skipped: {eval_path}")
        results["eval"] = {"skipped": True, "path": eval_path}
    else:
        if resume:
            _print_missing("eval", eval_outputs)
        print("eval running")
        _print_stage("evaluate", cfg, eval_path)
        results["eval"] = evaluate.run(cfg, split="test")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/voc_4gb.yaml")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--nc_project_path", default=None)
    parser.add_argument("--use_nc_voclt", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--skip-cache", action="store_true")
    parser.add_argument("--skip-diffusion", action="store_true", help="Skip LAD Stable Diffusion timestep feature cache.")
    parser.add_argument("--skip-score", action="store_true", help="Skip class-conditioned diffusion evidence score cache.")
    parser.add_argument("--skip-head", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(
        args.config,
        synthetic=args.synthetic,
        resume=args.resume,
        skip_baseline=args.skip_baseline,
        skip_cache=args.skip_cache,
        skip_diffusion=args.skip_diffusion,
        skip_score=args.skip_score,
        skip_head=args.skip_head,
        skip_eval=args.skip_eval,
        nc_project_path=args.nc_project_path,
        use_nc_voclt=args.use_nc_voclt if args.use_nc_voclt else None,
    )


if __name__ == "__main__":
    main()
