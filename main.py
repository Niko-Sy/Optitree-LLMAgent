from __future__ import annotations

import asyncio
import json
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, Union

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

# Support running this file directly via: python main.py
# while still using package-qualified imports across the codebase.
if __package__ in (None, ""):
    _package_root = Path(__file__).resolve().parent
    _project_root = _package_root.parent
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))

from llm_service.config import load_config
from llm_service.contracts import ErrorEvent, FaultTreeRequest, ProgressEvent, ResultEvent
from llm_service.pipeline.fault_tree import run_fault_tree_pipeline
from llm_service.resources import cleanup_resources, load_resources

QueueItem = Union[str, Dict[str, Any]]
DEBUG_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"


def _safe_filename_part(value: str, fallback: str = "trace") -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "-" for ch in str(value or ""))
    cleaned = cleaned.strip("-")
    return cleaned or fallback


def _save_tree_debug_artifacts(
    stage1_model_analysis: Dict[str, Any],
    stage2_model_analysis: Dict[str, Any],
    merged_fault_tree: Dict[str, Any],
    backend_fault_tree: Dict[str, Any],
    trace_id: str,
) -> Dict[str, str]:
    DEBUG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_trace_id = _safe_filename_part(trace_id, fallback="trace")

    stage1_path = DEBUG_OUTPUT_DIR / f"{timestamp}_{safe_trace_id}_stage1_model_analysis.json"
    stage2_path = DEBUG_OUTPUT_DIR / f"{timestamp}_{safe_trace_id}_stage2_model_analysis.json"
    merged_path = DEBUG_OUTPUT_DIR / f"{timestamp}_{safe_trace_id}_merged_fault_tree_raw.json"
    backend_path = DEBUG_OUTPUT_DIR / f"{timestamp}_{safe_trace_id}_fault_tree_backend.json"

    with stage1_path.open("w", encoding="utf-8") as f:
        json.dump(stage1_model_analysis, f, ensure_ascii=False, indent=2, default=str)

    with stage2_path.open("w", encoding="utf-8") as f:
        json.dump(stage2_model_analysis, f, ensure_ascii=False, indent=2, default=str)

    with merged_path.open("w", encoding="utf-8") as f:
        json.dump(merged_fault_tree, f, ensure_ascii=False, indent=2, default=str)

    with backend_path.open("w", encoding="utf-8") as f:
        json.dump(backend_fault_tree, f, ensure_ascii=False, indent=2, default=str)

    return {
        "stage1ModelAnalysisPath": str(stage1_path),
        "stage2ModelAnalysisPath": str(stage2_path),
        "mergedFaultTreePath": str(merged_path),
        "backendFaultTreePath": str(backend_path),
    }


def _build_fault_tree_request_snapshot(
    request: Request,
    payload: FaultTreeRequest,
    trace_id: str,
) -> Dict[str, Any]:
    client = request.client
    return {
        "savedAt": datetime.now().isoformat(timespec="milliseconds"),
        "endpoint": "/generate/fault-tree",
        "method": request.method,
        "url": str(request.url),
        "traceId": trace_id,
        "requestFormat": FaultTreeRequest.model_json_schema(),
        "requestContent": payload.model_dump(mode="json"),
        "headers": dict(request.headers),
        "queryParams": dict(request.query_params),
        "pathParams": dict(request.path_params),
        "client": {
            "host": getattr(client, "host", "") if client else "",
            "port": getattr(client, "port", None) if client else None,
        },
    }


def _save_request_debug_artifact(
    request_snapshot: Dict[str, Any],
    trace_id: str,
) -> str:
    DEBUG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_trace_id = _safe_filename_part(trace_id, fallback="trace")
    request_path = DEBUG_OUTPUT_DIR / f"{timestamp}_{safe_trace_id}_api_request_payload.json"

    with request_path.open("w", encoding="utf-8") as f:
        json.dump(request_snapshot, f, ensure_ascii=False, indent=2, default=str)

    print(f"[fault-tree-request] request snapshot saved path={request_path}")
    print("[fault-tree-request] full request format and content:")
    print(json.dumps(request_snapshot, ensure_ascii=False, indent=2, default=str))

    return str(request_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()
    resources = load_resources(config)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fault-tree-pipeline")

    app.state.config = config
    app.state.resources = resources
    app.state.executor = executor

    try:
        yield
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
        cleanup_resources(resources)


app = FastAPI(title="fault-tree-llm-service", version="0.1.0", lifespan=lifespan)


@app.get("/healthz")
def healthz(request: Request) -> JSONResponse:
    resources = getattr(request.app.state, "resources", None)
    ready = resources is not None
    cache_snapshot = resources.index_cache.snapshot() if ready else {}
    return JSONResponse(
        {
            "ok": ready,
            "resourcesReady": ready,
            "cacheEntries": len(cache_snapshot),
        }
    )


@app.post("/generate/fault-tree")
async def generate_fault_tree(request: Request, payload: FaultTreeRequest) -> StreamingResponse:
    resources = request.app.state.resources
    executor: ThreadPoolExecutor = request.app.state.executor

    resolved_trace_id = str(payload.traceId or "").strip() or f"trace-{uuid.uuid4().hex[:12]}"
    req = payload.model_copy(update={"traceId": resolved_trace_id})
    request_snapshot = _build_fault_tree_request_snapshot(request, req, resolved_trace_id)

    queue: asyncio.Queue[QueueItem] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit_progress(stage: str, progress: int, message: str) -> None:
        event = ProgressEvent(stage=stage, progress=progress, message=message).model_dump()
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def _run_sync_pipeline() -> None:
        request_payload_path = ""
        request_payload_save_error = ""
        try:
            try:
                request_payload_path = _save_request_debug_artifact(
                    request_snapshot=request_snapshot,
                    trace_id=resolved_trace_id,
                )
            except Exception as req_artifact_exc:
                request_payload_save_error = f"{type(req_artifact_exc).__name__}: {req_artifact_exc}"
                print(f"[fault-tree-request] request snapshot save failed error={request_payload_save_error}")

            result_payload = run_fault_tree_pipeline(req, resources, emit_progress)

            merged_fault_tree = result_payload.get("mergedFaultTree", {})
            if not isinstance(merged_fault_tree, dict):
                merged_fault_tree = result_payload.get("validatedFaultTree", {})
                if not isinstance(merged_fault_tree, dict):
                    merged_fault_tree = {}

            backend_fault_tree = result_payload.get("faultTree", {})
            if not isinstance(backend_fault_tree, dict):
                raise ValueError("pipeline result missing backend faultTree object")

            stage1_model_analysis = result_payload.get("stage1ModelAnalysis", {})
            if not isinstance(stage1_model_analysis, dict):
                stage1_model_analysis = {}

            stage2_model_analysis = result_payload.get("stage2ModelAnalysis", {})
            if not isinstance(stage2_model_analysis, dict):
                stage2_model_analysis = {}

            summary_payload = result_payload.get("summary", {})
            if not isinstance(summary_payload, dict):
                summary_payload = {}
            else:
                summary_payload = dict(summary_payload)

            try:
                artifact_paths = _save_tree_debug_artifacts(
                    stage1_model_analysis=stage1_model_analysis,
                    stage2_model_analysis=stage2_model_analysis,
                    merged_fault_tree=merged_fault_tree,
                    backend_fault_tree=backend_fault_tree,
                    trace_id=resolved_trace_id,
                )
                if request_payload_path:
                    artifact_paths["requestPayloadPath"] = request_payload_path
                if request_payload_save_error:
                    artifact_paths["requestPayloadSaveError"] = request_payload_save_error
                summary_payload["debugOutput"] = artifact_paths
            except Exception as artifact_exc:
                debug_output = {
                    "saveError": f"{type(artifact_exc).__name__}: {artifact_exc}",
                }
                if request_payload_path:
                    debug_output["requestPayloadPath"] = request_payload_path
                if request_payload_save_error:
                    debug_output["requestPayloadSaveError"] = request_payload_save_error
                summary_payload["debugOutput"] = debug_output

            event = ResultEvent(
                faultTree=backend_fault_tree,
                faultCodes=result_payload["faultCodes"],
                accuracy=result_payload.get("accuracy", 0.0),
                traceId=resolved_trace_id,
                summary=summary_payload,
            ).model_dump()
            loop.call_soon_threadsafe(queue.put_nowait, event)
        except Exception as exc:
            error_event = ErrorEvent(message=f"{type(exc).__name__}: {exc}").model_dump()
            loop.call_soon_threadsafe(queue.put_nowait, error_event)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, "[DONE]")

    loop.run_in_executor(executor, _run_sync_pipeline)

    async def event_stream() -> AsyncGenerator[str, None]:
        while True:
            item = await queue.get()
            if item == "[DONE]":
                yield "data: [DONE]\n\n"
                return
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=headers)


def main() -> None:
    config = load_config()
    uvicorn.run(
        "llm_service.main:app",
        host=config.server_host,
        port=config.server_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
