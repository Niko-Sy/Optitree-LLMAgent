from __future__ import annotations

import gc
import time
from typing import Any, Callable, TypeVar

import torch

from ..audit import emit_audit_event

T = TypeVar("T")

# "cuda" intentionally excluded: it matches unrelated CUDA errors (driver, version).
# torch.cuda.OutOfMemoryError (PyTorch ≥ 2.0) is the authoritative type check.
_OOM_KEYWORDS = ("out of memory", "triton", "cublas")


def _is_oom_error(exc: BaseException) -> bool:
    oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(exc, oom_type):
        return True
    text = str(exc).lower()
    return any(keyword in text for keyword in _OOM_KEYWORDS)


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _vram_stat_line() -> str:
    if not torch.cuda.is_available():
        return "alloc=0.00GB peak=0.00GB total=0.00GB device=cpu"

    device = torch.cuda.current_device()
    alloc_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    return f"alloc={alloc_gb:.2f}GB peak={peak_gb:.2f}GB total={total_gb:.2f}GB device=cuda:{device}"


def log_vram(label: str) -> None:
    print(f"[vram] {label} | {_vram_stat_line()}")


def stage_boundary_cleanup(label: str) -> None:
    _cleanup_cuda()
    log_vram(label)


def run_stage_with_retry(
    stage_name: str,
    fn: Callable[[], T],
    oom_retries: int = 3,
    other_retries: int = 1,
    oom_wait_seconds: float = 0.2,
    trace_id: str = "",
    audit_config: Any = None,
) -> T:
    oom_attempts = 0
    normal_attempts = 0

    while True:
        try:
            return fn()
        except Exception as exc:
            if _is_oom_error(exc) and oom_attempts < oom_retries:
                oom_attempts += 1
                print(f"[Warn] stage_oom_retry stage={stage_name} attempt={oom_attempts} error={exc}")
                emit_audit_event(
                    audit_config,
                    trace_id,
                    stage_name,
                    "retry_oom",
                    level="warn",
                    attempt=oom_attempts,
                    maxRetries=oom_retries,
                    errorType=type(exc).__name__,
                    error=str(exc),
                )
                _cleanup_cuda()
                if oom_wait_seconds > 0:
                    time.sleep(oom_wait_seconds)
                continue
            if normal_attempts < other_retries:
                normal_attempts += 1
                print(f"[Warn] stage_retry stage={stage_name} attempt={normal_attempts} error={exc}")
                emit_audit_event(
                    audit_config,
                    trace_id,
                    stage_name,
                    "retry_non_oom",
                    level="warn",
                    attempt=normal_attempts,
                    maxRetries=other_retries,
                    errorType=type(exc).__name__,
                    error=str(exc),
                )
                continue
            emit_audit_event(
                audit_config,
                trace_id,
                stage_name,
                "stage_failed",
                level="error",
                oomAttempts=oom_attempts,
                normalAttempts=normal_attempts,
                errorType=type(exc).__name__,
                error=str(exc),
            )
            raise RuntimeError(f"stage={stage_name} failed: {type(exc).__name__}: {exc}") from exc
