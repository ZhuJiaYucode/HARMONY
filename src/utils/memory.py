from __future__ import annotations

from contextlib import nullcontext
from typing import Callable

import torch


def get_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda")
    return nullcontext()


def print_gpu_memory(prefix: str = "gpu") -> dict[str, float | str]:
    if not torch.cuda.is_available():
        return {"device": "cpu", "allocated_mb": 0.0, "reserved_mb": 0.0}
    allocated = torch.cuda.max_memory_allocated() / (1024**2)
    reserved = torch.cuda.max_memory_reserved() / (1024**2)
    info = {
        "device": torch.cuda.get_device_name(0),
        "allocated_mb": round(allocated, 2),
        "reserved_mb": round(reserved, 2),
    }
    print(f"{prefix}: {info}")
    return info


def try_with_oom_fallback(train_fn: Callable[[int], object], batch_size_list: list[int]):
    last_error: RuntimeError | None = None
    for batch_size in batch_size_list:
        try:
            return train_fn(batch_size)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            last_error = exc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"CUDA OOM at batch_size={batch_size}; retrying smaller batch.")
    if last_error is not None:
        raise last_error
    raise ValueError("batch_size_list must not be empty")
