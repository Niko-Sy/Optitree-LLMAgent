from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Set

from ..audit import emit_audit_event, summarize_list
from ..convert_fault_tree_to_backend import convert_fault_tree_for_backend
from ..contracts import FaultTreeRequest, clamp_server_progress
from ..harness.stage_harness import run_stage_with_retry, stage_boundary_cleanup
from ..resources import GlobalResources
from ..tree.assembler import assemble_fault_tree
from ..tree.validator import validate_and_normalize_tree, validate_tree_shape
from .stages import (
    stage1_extract_fault_codes,
    stage2_build_skeleton,
    stage3_chunk_and_index,
    stage4_generate_subtrees,
)


ProgressEmitter = Callable[[str, int, str], None]


def _emit(emit_progress: ProgressEmitter, stage: str, progress: int, message: str) -> None:
    emit_progress(stage, clamp_server_progress(progress), message)


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _extract_accuracy(quality_metrics: Dict[str, Any]) -> float:
    if not isinstance(quality_metrics, dict):
        return 0.0

    for key in ("accuracy", "score", "qualityScore", "overallScore"):
        if key in quality_metrics:
            return _to_float(quality_metrics.get(key), 0.0)
    return 0.0


def _collect_code_union(module_to_codes: Dict[str, Iterable[str]]) -> Set[str]:
    union: Set[str] = set()
    for codes in module_to_codes.values():
        for code in codes:
            normalized = str(code or "").strip()
            if normalized:
                union.add(normalized)
    return union


def _audit_module_union_consistency(
    request: FaultTreeRequest,
    resources: GlobalResources,
    stage_name: str,
    module_to_codes: Dict[str, Iterable[str]],
    expected_codes: Iterable[str],
) -> Dict[str, Any]:
    expected_set = {str(code or "").strip() for code in expected_codes if str(code or "").strip()}
    union_set = _collect_code_union(module_to_codes)
    missing = sorted(expected_set - union_set)
    extra = sorted(union_set - expected_set)
    matched = not missing and not extra
    emit_audit_event(
        resources.config,
        request.traceId,
        stage_name,
        "module_to_codes_union_check",
        level="info" if matched else "warn",
        expectedCount=len(expected_set),
        unionCount=len(union_set),
        matched=matched,
        missingFromUnion=summarize_list(resources.config, missing),
        extraInUnion=summarize_list(resources.config, extra),
    )
    return {
        "matched": matched,
        "expectedCount": len(expected_set),
        "unionCount": len(union_set),
        "missing": missing,
        "extra": extra,
    }


def run_fault_tree_pipeline(
    request: FaultTreeRequest,
    resources: GlobalResources,
    emit_progress: ProgressEmitter,
) -> Dict[str, Any]:
    stage3_result = None
    stage4_result = None
    stage5_assembly = None
    quality_metrics: Dict[str, Any] = {}
    backend_fault_tree: Dict[str, Any] = {}
    stage2_union_audit: Dict[str, Any] = {}
    stage3_union_audit: Dict[str, Any] = {}
    stage4_union_audit: Dict[str, Any] = {}
    stage4_dispatch_audit: Dict[str, Any] = {}

    _emit(emit_progress, "stage1_extract_fault_codes", 0, "Stage 1: extracting fault codes")
    stage1_result = run_stage_with_retry(
        "stage1_extract_fault_codes",
        lambda: stage1_extract_fault_codes(request, resources),
        trace_id=request.traceId,
        audit_config=resources.config,
    )
    _emit(emit_progress, "stage1_extract_fault_codes", 15, "Stage 1 completed")

    _emit(emit_progress, "stage2_build_skeleton", 15, "Stage 2: building skeleton tree")
    stage2_result = run_stage_with_retry(
        "stage2_build_skeleton",
        lambda: stage2_build_skeleton(stage1_result, resources, trace_id=request.traceId),
        trace_id=request.traceId,
        audit_config=resources.config,
    )
    stage2_union_audit = _audit_module_union_consistency(
        request=request,
        resources=resources,
        stage_name="stage2_build_skeleton",
        module_to_codes=stage1_result.module_to_codes,
        expected_codes=stage1_result.fault_code_list,
    )
    _emit(emit_progress, "stage2_build_skeleton", 25, "Stage 2 completed")

    _emit(emit_progress, "stage3_indexing", 25, "Stage 3: chunking and indexing")
    stage3_result = run_stage_with_retry(
        "stage3_indexing",
        lambda: stage3_chunk_and_index(request, resources),
        trace_id=request.traceId,
        audit_config=resources.config,
    )
    stage3_union_audit = _audit_module_union_consistency(
        request=request,
        resources=resources,
        stage_name="stage3_indexing",
        module_to_codes=stage1_result.module_to_codes,
        expected_codes=stage1_result.fault_code_list,
    )

    _emit(emit_progress, "stage3_indexing", 35, "Stage 3 completed")
    stage_boundary_cleanup("stage3_complete")

    _emit(emit_progress, "stage4_serial_rag", 35, "Stage 4: serial RAG generation")

    def _on_stage4_progress(done: int, total: int, message: str) -> None:
        if total <= 0:
            mapped = 90
        else:
            mapped = 35 + int((done / total) * 55)
        mapped = min(mapped, 90)
        _emit(emit_progress, "stage4_serial_rag", mapped, message)

    try:
        stage4_result = run_stage_with_retry(
            "stage4_serial_rag",
            lambda: stage4_generate_subtrees(
                request=request,
                stage1=stage1_result,
                stage3=stage3_result,
                resources=resources,
                on_progress=_on_stage4_progress,
            ),
            oom_retries=1,
            other_retries=0,
            trace_id=request.traceId,
            audit_config=resources.config,
        )
    finally:
        if stage3_result is not None:
            resources.index_cache.release(stage3_result.index_handle)

    stage4_union_audit = _audit_module_union_consistency(
        request=request,
        resources=resources,
        stage_name="stage4_serial_rag",
        module_to_codes=stage1_result.module_to_codes,
        expected_codes=stage1_result.fault_code_list,
    )

    expected_codes = set(stage1_result.fault_code_list)
    stage4_codes = {item.code for item in stage4_result.results if str(item.code or "").strip()}
    missing_in_stage4 = sorted(expected_codes - stage4_codes)
    extra_in_stage4 = sorted(stage4_codes - expected_codes)
    dispatch_count_match = (stage4_result.ok_count + stage4_result.failed_count) == len(stage1_result.fault_code_list)
    stage4_dispatch_audit = {
        "matched": dispatch_count_match and not missing_in_stage4 and not extra_in_stage4,
        "expectedFaultCodeCount": len(stage1_result.fault_code_list),
        "okCount": stage4_result.ok_count,
        "failedCount": stage4_result.failed_count,
        "resultCount": len(stage4_result.results),
        "countMatched": dispatch_count_match,
        "missing": missing_in_stage4,
        "extra": extra_in_stage4,
    }
    emit_audit_event(
        resources.config,
        request.traceId,
        "stage4_serial_rag",
        "dispatch_integrity_check",
        level="info" if stage4_dispatch_audit["matched"] else "warn",
        expectedFaultCodeCount=stage4_dispatch_audit["expectedFaultCodeCount"],
        okCount=stage4_dispatch_audit["okCount"],
        failedCount=stage4_dispatch_audit["failedCount"],
        resultCount=stage4_dispatch_audit["resultCount"],
        countMatched=stage4_dispatch_audit["countMatched"],
        missingFromDispatch=summarize_list(resources.config, stage4_dispatch_audit["missing"]),
        extraInDispatch=summarize_list(resources.config, stage4_dispatch_audit["extra"]),
    )

    _emit(emit_progress, "stage4_serial_rag", 90, "Stage 4 completed")
    stage_boundary_cleanup("stage4_complete_pre_stage5")

    _emit(emit_progress, "stage5_aggregate_validate", 90, "Stage 5: assembling final tree")

    failed_codes = {
        item.code: (item.error or "生成失败，请人工复核")
        for item in stage4_result.results
        if item.status != "ok"
    }
    code_to_tree = {
        item.code: item.tree
        for item in stage4_result.results
        if isinstance(item.tree, dict)
    }

    stage5_assembly = run_stage_with_retry(
        "stage5_assemble",
        lambda: assemble_fault_tree(
            skeleton=stage2_result.skeleton_tree,
            top_event=stage1_result.top_event,
            module_to_codes=stage1_result.module_to_codes,
            code_to_fault=stage1_result.code_to_fault,
            code_to_tree=code_to_tree,
            failed_codes=failed_codes,
            fallback_threshold=0.8,
            trace_id=request.traceId,
            audit_config=resources.config,
        ),
        trace_id=request.traceId,
        audit_config=resources.config,
    )

    _emit(emit_progress, "stage5_aggregate_validate", 95, "Stage 5: validating and normalizing tree")
    assembled_tree = validate_tree_shape(stage5_assembly.tree)
    validated_tree, quality_metrics = run_stage_with_retry(
        "stage5_validate",
        lambda: validate_and_normalize_tree(
            assembled_tree,
            expected_fault_codes=stage1_result.fault_code_list,
            canonical_code_to_fault=stage1_result.canonical_code_to_fault,
            merge_mode=resources.config.dedup.stage5_merge_mode,
            and_gate_auto_downgrade=resources.config.dedup.and_gate_auto_downgrade_enabled,
        ),
        trace_id=request.traceId,
        audit_config=resources.config,
    )

    _emit(emit_progress, "stage5_aggregate_validate", 97, "Stage 5: converting backend payload")
    backend_fault_tree = run_stage_with_retry(
        "stage5_convert_backend",
        lambda: convert_fault_tree_for_backend(
            tree_root=validated_tree,
            project_id=request.projectId,
            source_summary={
                "traceId": request.traceId,
                "phase": "phase0-phase7",
                "qualityMetrics": quality_metrics,
            },
        ),
        oom_retries=0,
        other_retries=1,
        trace_id=request.traceId,
        audit_config=resources.config,
    )

    _emit(emit_progress, "stage5_aggregate_validate", 98, "Stage 5 completed")
    stage_boundary_cleanup("stage5_complete")

    return {
        "stage1ModelAnalysis": stage1_result.model_analysis,
        "stage2ModelAnalysis": stage2_result.model_analysis,
        "mergedFaultTree": stage5_assembly.tree,
        "validatedFaultTree": validated_tree,
        "faultTree": backend_fault_tree,
        "faultCodes": stage1_result.fault_code_list,
        "accuracy": _extract_accuracy(quality_metrics),
        "summary": {
            "phase": "phase0-phase7",
            "faultCodeCount": len(stage1_result.fault_code_list),
            "stage4OkCount": stage4_result.ok_count,
            "stage4FailedCount": stage4_result.failed_count,
            "stage5FallbackUsed": bool(stage5_assembly.fallback_used),
            "qualityMetrics": quality_metrics,
            "backendRootId": backend_fault_tree.get("rootId", ""),
            "backendNodeCount": len(backend_fault_tree.get("nodes", [])),
            "backendEdgeCount": len(backend_fault_tree.get("edges", [])),
            "backendWarningCount": len(
                ((backend_fault_tree.get("meta") or {}).get("warnings") or [])
                if isinstance(backend_fault_tree.get("meta"), dict)
                else []
            ),
        },
    }
