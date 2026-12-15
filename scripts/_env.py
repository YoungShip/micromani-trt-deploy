"""Shared environment and TensorRT/CUDA library path helpers.

All external checkpoints, datasets, and SDK roots are configured via CLI arguments
or environment variables — no machine-specific paths are hardcoded.
"""
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", str(REPO_ROOT / "artifacts")))
DEFAULT_BENCHMARKS_DIR = Path(os.environ.get("BENCHMARKS_DIR", str(REPO_ROOT / "benchmarks")))


def stats_ms(arr) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean": round(float(a.mean()), 4),
        "std": round(float(a.std()), 4),
        "p50": round(float(np.percentile(a, 50)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "p99": round(float(np.percentile(a, 99)), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
    }


def register_cuda_and_trt_libs(trt_root: str | None = None) -> None:
    """Register TensorRT and PyTorch CUDA/cuDNN shared library directories (Windows & Linux)."""
    import torch

    candidate_dirs = []
    root = trt_root or os.environ.get("TRT_ROOT", "")
    if root:
        candidate_dirs.append(os.path.join(root, "lib"))
    candidate_dirs.append(os.path.join(os.path.dirname(torch.__file__), "lib"))

    valid = [p for p in candidate_dirs if os.path.isdir(p)]
    if valid:
        os.environ["PATH"] = os.pathsep.join(valid) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            for p in valid:
                os.add_dll_directory(p)


def attach_policy_code_dir(code_dir: str | None = None) -> None:
    """Optionally add custom policy extension directory (e.g., relative-action patch) to sys.path."""
    path = code_dir or os.environ.get("POLICY_CODE_DIR", "")
    if path and path not in sys.path:
        sys.path.insert(0, path)
