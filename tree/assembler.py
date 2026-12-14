from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any, Dict, List

from ..audit import emit_audit_event, summarize_list


_CODE_RE = re.compile(r"[A-Za-z]\d{5}(?:\s*[（(][A-Za-z][)）])?")
_PLACEHOLDER_TREATMENT = "生成失败，请人工复核"


@dataclass(frozen=True)
class AssemblyResult:
    tree: Dict[str, Any]
    fallback_used: bool
    replacement_hits: int
    replacement_total: int
    replacement_rate: float
    unresolved_placeholders: List[str]


@dataclass
class _ReplacementCounter:
    total: int = 0
    hits: int = 0


def _extract_fault_code(text: str) -> str:
    match = _CODE_RE.search(text or "")
    return match.group(0).strip() if match else ""


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", "", str(value or ""))


def _build_placeholder_leaf(label: str, reason: str) -> Dict[str, Any]:
    note = str(reason or "子树生成缺失")
    return {
        "label": str(label or "UNKNOWN"),
        "type": "Basic Events",
        "logic_gate": "OR",
        "children": [],
        "treatment": _PLACEHOLDER_TREATMENT,
        "evidence": f"{note}",
    }


def _build_placeholder_lookup(code_to_fault: Dict[str, str]) -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for code, fault in code_to_fault.items():
        code_text = str(code or "").strip()
        fault_text = str(fault or "").strip()
        if not code_text:
            continue

        lookup[code_text] = code_text
        normalized_code = _normalize_text(code_text)
        if normalized_code:
            lookup[normalized_code] = code_text

        if fault_text:
            lookup[fault_text] = code_text
            normalized_fault = _normalize_text(fault_text)
            if normalized_fault:
                lookup[normalized_fault] = code_text
    return lookup


def _resolve_placeholder_code(placeholder_text: str, placeholder_lookup: Dict[str, str]) -> str:
    raw = str(placeholder_text or "").strip()
    if not raw:
        return ""

    direct = placeholder_lookup.get(raw)
    if direct:
        return direct

    normalized = placeholder_lookup.get(_normalize_text(raw))
    if normalized:
        return normalized

    return _extract_fault_code(raw)


def _ensure_code_anchor(code: str, subtree: Dict[str, Any]) -> Dict[str, Any]:
    label = str(subtree.get("label", "")).strip()
    label_code = _extract_fault_code(label)
    if code and (label_code == code or code in label):
        return subtree

    return {
        "label": code or label or "UNKNOWN",
        "type": "Intermediate Events",
        "logic_gate": "OR",
        "children": [subtree],
        "treatment": "",
        "evidence": "",
    }


def _replace_children_placeholders(
    node: Dict[str, Any],
    placeholder_lookup: Dict[str, str],
    code_to_tree: Dict[str, Dict[str, Any]],
    failed_codes: Dict[str, str],
    counter: _ReplacementCounter,
    unresolved: List[str],
) -> Dict[str, Any]:
    children = node.get("children", [])
    if isinstance(children, list):
        rebuilt_children: List[Any] = []
        for child in children:
            if isinstance(child, str):
                counter.total += 1
                placeholder = child.strip()
                code = _resolve_placeholder_code(placeholder, placeholder_lookup)
                subtree = code_to_tree.get(code) if code else None

                if isinstance(subtree, dict):
                    rebuilt_children.append(copy.deepcopy(subtree))
                    counter.hits += 1
                else:
                    reason = failed_codes.get(code, "") if code else ""
                    rebuilt_children.append(_build_placeholder_leaf(code or placeholder, reason or f"未找到子树: {placeholder}"))
                    unresolved.append(placeholder)
                continue

            if isinstance(child, dict):
                rebuilt_children.append(
                    _replace_children_placeholders(
                        child,
                        placeholder_lookup,
                        code_to_tree,
                        failed_codes,
                        counter,
                        unresolved,
                    )
                )
                continue

            if isinstance(child, list):
                nested_dict = {
                    "children": child,
                    "label": "nested",
                    "type": "Intermediate Events",
                    "logic_gate": "OR",
                    "treatment": "",
                    "evidence": "",
                }
                rebuilt_children.append(
                    _replace_children_placeholders(
                        nested_dict,
                        placeholder_lookup,
                        code_to_tree,
                        failed_codes,
                        counter,
                        unresolved,
                    )
                )
                continue

            rebuilt_children.append(child)
        node["children"] = rebuilt_children

    for key, value in list(node.items()):
        if key == "children":
            continue
        if isinstance(value, dict):
            node[key] = _replace_children_placeholders(
                value,
                placeholder_lookup,
                code_to_tree,
                failed_codes,
                counter,
                unresolved,
            )
            continue
        if isinstance(value, list):
            rebuilt_list: List[Any] = []
            for item in value:
                if isinstance(item, dict):
                    rebuilt_list.append(
                        _replace_children_placeholders(
                            item,
                            placeholder_lookup,
                            code_to_tree,
                            failed_codes,
                            counter,
                            unresolved,
                        )
                    )
                else:
                    rebuilt_list.append(item)
            node[key] = rebuilt_list

    return node


def deterministic_aggregate(
    top_event: str,
    module_to_codes: Dict[str, List[str]],
    code_to_tree: Dict[str, Dict[str, Any]],
    failed_codes: Dict[str, str],
) -> Dict[str, Any]:
    if not module_to_codes:
        fallback_codes = [code for code in code_to_tree.keys() if str(code).strip()]
        module_to_codes = {"未分类模块": fallback_codes}

    root = {
        "label": str(top_event or "系统故障(root)"),
        "type": "Top Event",
        "logic_gate": "OR",
        "children": [],
        "treatment": "",
        "evidence": "",
    }

    for module, codes in module_to_codes.items():
        module_node = {
            "label": str(module or "未分类模块"),
            "type": "Intermediate Events",
            "logic_gate": "OR",
            "children": [],
            "treatment": "",
            "evidence": "",
        }

        for code in codes:
            code_text = str(code or "").strip()
            subtree = code_to_tree.get(code_text)
            if not isinstance(subtree, dict):
                reason = failed_codes.get(code_text, "未生成该故障码子树")
                subtree = _build_placeholder_leaf(code_text or "UNKNOWN", reason)
            module_node["children"].append(_ensure_code_anchor(code_text, copy.deepcopy(subtree)))

        root["children"].append(module_node)

    return root


def assemble_fault_tree(
    skeleton: Dict[str, Any],
    top_event: str,
    module_to_codes: Dict[str, List[str]],
    code_to_fault: Dict[str, str],
    code_to_tree: Dict[str, Dict[str, Any]],
    failed_codes: Dict[str, str],
    fallback_threshold: float = 0.8,
    trace_id: str = "",
    audit_config: Any = None,
) -> AssemblyResult:
    if not isinstance(skeleton, dict):
        fallback = deterministic_aggregate(top_event, module_to_codes, code_to_tree, failed_codes)
        return AssemblyResult(
            tree=fallback,
            fallback_used=True,
            replacement_hits=0,
            replacement_total=0,
            replacement_rate=0.0,
            unresolved_placeholders=["<invalid_skeleton>"] if skeleton is not None else [],
        )

    placeholder_lookup = _build_placeholder_lookup(code_to_fault)
    counter = _ReplacementCounter()
    unresolved: List[str] = []
    assembled = copy.deepcopy(skeleton)

    assembled = _replace_children_placeholders(
        assembled,
        placeholder_lookup,
        code_to_tree,
        failed_codes,
        counter,
        unresolved,
    )

    replacement_rate = 1.0 if counter.total == 0 else (counter.hits / counter.total)
    fallback_used = counter.total > 0 and replacement_rate < float(fallback_threshold)
    if fallback_used:
        assembled = deterministic_aggregate(top_event, module_to_codes, code_to_tree, failed_codes)

    unresolved_unique: List[str] = []
    seen = set()
    for item in unresolved:
        if item in seen:
            continue
        seen.add(item)
        unresolved_unique.append(item)

    emit_audit_event(
        audit_config,
        trace_id,
        "stage5_assemble",
        "replacement_quality_signal",
        replacementHits=counter.hits,
        replacementTotal=counter.total,
        replacementRate=replacement_rate,
        fallbackThreshold=float(fallback_threshold),
        fallbackUsed=fallback_used,
        unresolvedPlaceholders=summarize_list(audit_config, unresolved_unique),
    )

    return AssemblyResult(
        tree=assembled,
        fallback_used=fallback_used,
        replacement_hits=counter.hits,
        replacement_total=counter.total,
        replacement_rate=replacement_rate,
        unresolved_placeholders=unresolved_unique,
    )


def passthrough_skeleton_tree(skeleton: Dict[str, Any]) -> Dict[str, Any]:
    """Phase 0-3 return path. Full aggregation arrives in phase 7."""

    return skeleton
