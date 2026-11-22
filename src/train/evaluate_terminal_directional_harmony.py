from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch

from scripts.freeze_harmony_terminal_protocol import verify_manifest
from src.models.directional_evidence_calibrator import DirectionalEvidenceCalibrator
from src.models.semantic_spatial_harmony import SpatialSemanticHarmonyPosterior
from src.train.fit_directional_evidence_calibrator import _apply, _full_reliability
from src.train.train_crossfit_directional_harmony import _apply_terminal_source_ablation
from src.train.train_semantic_spatial_harmony import _aligned_payload, _metrics, _predict
from src.utils.config import get_section, load_config
from src.utils.io import save_json, stage_dirs, torch_load, torch_save


def _claim_single_attempt(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"locked test has already been attempted: {path}") from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write("single locked-test attempt claimed\n")


def _validate_locked_section(
    root: Path,
    section: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, Path]:
    required = (
        "manifest",
        "candidate_config",
        "posterior_checkpoint",
        "calibrator_checkpoint",
        "source_text_features",
    )
    missing = [field for field in required if not section.get(field)]
    if missing:
        raise ValueError(f"terminal_locked_test is missing fields: {missing}")
    if bool(section.get("parameter_search", False)):
        raise ValueError("locked terminal test forbids parameter search")
    if bool(section.get("uses_test_for_selection", False)):
        raise ValueError("locked terminal test forbids test-based selection")
    if section.get("evaluation_protocol") != manifest.get("evaluation_protocol"):
        raise ValueError("locked-test evaluation protocol differs from the manifest")
    section_count = section.get("expected_num_images")
    manifest_count = manifest.get("expected_num_images")
    if section_count != manifest_count:
        raise ValueError("locked-test sample count differs from the manifest")
    paths = {field: (root / str(section[field])).resolve() for field in required}
    for field, path in paths.items():
        path.relative_to(root.resolve())
        if not path.is_file():
            raise FileNotFoundError(path)
    if _relative(root, paths["candidate_config"]) != manifest["candidate_config"]:
        raise ValueError("locked-test candidate config differs from the manifest")
    tracked = set(manifest.get("files", {}))
    for field in ("posterior_checkpoint", "calibrator_checkpoint", "source_text_features"):
        relative = _relative(root, paths[field])
        if relative not in tracked:
            raise ValueError(f"{field} is not tracked by the terminal manifest")
    return paths


def _relative(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _new_calibrator(
    checkpoint: dict[str, Any],
    device: torch.device,
) -> DirectionalEvidenceCalibrator:
    parameters = checkpoint.get("parameters", {})
    model = DirectionalEvidenceCalibrator(
        alpha=float(parameters["alpha"]),
        beta=float(parameters["beta"]),
        tau=float(parameters["tau"]),
        temperature=float(parameters["temperature"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def run(config: str | Path | dict[str, Any]) -> dict[str, Any]:
    config_path = Path(config).resolve() if isinstance(config, (str, Path)) else None
    cfg = load_config(config)
    root = Path.cwd().resolve()
    section = dict(get_section(cfg, "terminal_locked_test"))
    if not section:
        raise ValueError("terminal_locked_test section is required")
    manifest_path = (root / str(section["manifest"])).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if config_path is None:
        raise ValueError("locked terminal evaluation requires a file-backed config")
    if _relative(root, config_path) != manifest.get("test_config"):
        raise ValueError("executed test config differs from the frozen manifest")
    verification = verify_manifest(root, manifest, phase="pretest")
    if not verification["verified"]:
        raise RuntimeError(f"terminal protocol verification failed: {verification['errors']}")
    paths = _validate_locked_section(root, section, manifest)

    dirs = stage_dirs(cfg["output_dir"])
    attempt_path = dirs["root"] / ".locked_test_attempted"
    _claim_single_attempt(attempt_path)
    device = torch.device(
        str(cfg.get("device", "cuda")) if torch.cuda.is_available() else "cpu"
    )
    payload = _apply_terminal_source_ablation(_aligned_payload(cfg, "test"), "full")
    expected_num_images = manifest.get("expected_num_images")
    if expected_num_images is not None and int(payload["labels"].shape[0]) != int(
        expected_num_images
    ):
        raise RuntimeError(
            "locked terminal test sample count mismatch: "
            f"expected {expected_num_images}, observed {payload['labels'].shape[0]}"
        )
    classes = int(payload["labels"].shape[1])
    if payload["scored_class_indices"] != list(range(classes)):
        raise RuntimeError("locked terminal test requires all-class equal-budget evidence")
    class_split = payload.get("class_split")
    if not class_split:
        raise ValueError("locked terminal test requires a train-defined class split")

    posterior_checkpoint = torch_load(paths["posterior_checkpoint"], map_location=device)
    posterior = SpatialSemanticHarmonyPosterior(
        **posterior_checkpoint["model_config"]
    ).to(device)
    posterior.load_state_dict(posterior_checkpoint["model"])
    posterior.eval()
    text_payload = torch_load(paths["source_text_features"], map_location="cpu")
    if text_payload.get("class_names") != payload["class_names"]:
        raise ValueError("locked class text features do not match test classes")
    output = _predict(
        posterior,
        payload,
        text_payload["features"].float(),
        int(section.get("posterior_batch_size", 256)),
        device,
    )
    reliability = _full_reliability(output["reliability"], payload)

    calibrator_checkpoint = torch_load(paths["calibrator_checkpoint"], map_location=device)
    if calibrator_checkpoint.get("uses_test") is not False:
        raise ValueError("calibrator checkpoint lacks uses_test=false provenance")
    if calibrator_checkpoint.get("parameters") != manifest["global_parameters"]:
        raise ValueError("calibrator parameters differ from the frozen manifest")
    calibrator = _new_calibrator(calibrator_checkpoint, device)
    directional = _apply(
        calibrator,
        payload["visual_logits"].float(),
        output["diffusion_logits"].float(),
        reliability,
        device,
    )
    baseline_metrics = _metrics(payload["visual_logits"], payload["labels"], class_split)
    diffusion_metrics = _metrics(output["diffusion_logits"], payload["labels"], class_split)
    fused_metrics = _metrics(directional["logits"], payload["labels"], class_split)
    summary = {
        "protocol": "HARMONY_terminal_allclass_single_locked_test_v1",
        "split": "test",
        "dataset": manifest["dataset"],
        "evaluation_protocol": manifest.get("evaluation_protocol"),
        "num_images": int(payload["labels"].shape[0]),
        "manifest": _relative(root, manifest_path),
        "global_parameters": manifest["global_parameters"],
        "parameter_count": 4,
        "uses_test_for_selection": False,
        "test_parameter_search": False,
        "manual_class_selection": False,
        "class_specific_parameters": False,
        "test_evaluations_for_locked_checkpoint": 1,
        "candidate_frozen_before_this_execution": True,
        "claims_globally_unseen_test": False,
        "test_access_context": manifest["test_access_context"],
        "baseline": baseline_metrics,
        "diffusion_only": diffusion_metrics,
        "fused": fused_metrics,
        "tail_gain_over_baseline": float(fused_metrics["tail_AP"] - baseline_metrics["tail_AP"]),
        "diffusion_tail_gain_over_baseline": float(
            diffusion_metrics["tail_AP"] - baseline_metrics["tail_AP"]
        ),
    }
    summary_path = dirs["logs"] / "terminal_directional_test_summary.json"
    torch_save(
        {
            "logits": directional["logits"],
            "diffusion_logits": output["diffusion_logits"],
            "baseline_logits": payload["visual_logits"].float(),
            "labels": payload["labels"].bool(),
            "image_ids": payload["image_ids"],
            "class_names": payload["class_names"],
            "class_split": class_split,
        },
        dirs["features"] / "terminal_directional_test_outputs.pt",
    )
    save_json(summary, summary_path)
    post_verification = verify_manifest(root, manifest, phase="posttest")
    if not post_verification["verified"]:
        raise RuntimeError(
            f"post-test terminal protocol verification failed: {post_verification['errors']}"
        )
    save_json(post_verification, dirs["logs"] / "terminal_protocol_posttest_verification.json")
    print(json.dumps(summary), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate one immutable HARMONY terminal locked test."
    )
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
