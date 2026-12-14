from __future__ import annotations

import copy
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple


_VALID_GATES = {"OR", "AND"}
_CODE_RE = re.compile(r"[A-Za-z]\d{5}(?:\s*[（(][A-Za-z][)）])?")
_PLACEHOLDER_TREATMENT = "生成失败，请人工复核"
_AND_JOINT_KEYWORDS = (
    "同时",
    "并且",
    "且",
    "共同",
    "同时满足",
    "缺一不可",
    "全部",
    "均需",
    "都要",
    "both",
    "jointly",
    "simultaneous",
)
_AND_SEQUENCE_KEYWORDS = (
    "先",
    "再",
    "然后",
    "之后",
    "步骤",
    "排查",
    "依次",
    "顺序",
    "逐项",
    "先后",
)


@dataclass
class _FixCounter:
    logic_gate_fixes: int = 0
    leaf_type_fixes: int = 0
    evidence_fixes: int = 0
    top_event_fixes: int = 0


@dataclass
class _MetricCounter:
    basic_event_total: int = 0
    basic_event_with_evidence: int = 0
    placeholder_nodes: int = 0


@dataclass
class _MergeCounter:
    duplicate_nodes_detected: int = 0
    duplicate_nodes_merged: int = 0
    reference_node_count: int = 0
    same_code_multi_label_count: int = 0
    subtree_nodes_collapsed: int = 0


def _normalize_code(code: str) -> str:
    text = str(code or "")
    text = text.replace("（", "(").replace("）", ")")
    text = text.replace("，", ",").replace("、", ",")
    return re.sub(r"\s+", "", text).upper()


def _extract_codes(text: str) -> List[str]:
    return [_normalize_code(item) for item in _CODE_RE.findall(str(text or ""))]


def _label_without_code(label: str) -> str:
    text = _CODE_RE.sub("", str(label or ""))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _extract_primary_code(label: str) -> str:
    codes = _extract_codes(label)
    return codes[0] if codes else ""


def _normalize_node(
    node: Any,
    fix_counter: _FixCounter,
    metric_counter: _MetricCounter,
    covered_codes: set,
    is_root: bool = False,
) -> Dict[str, Any]:
    if not isinstance(node, dict):
        node = {
            "label": str(node or "UNKNOWN"),
            "type": "Basic Events",
            "logic_gate": "OR",
            "children": [],
            "treatment": _PLACEHOLDER_TREATMENT,
            "evidence": "非法节点已自动修复",
        }

    label = str(node.get("label") or "UNKNOWN")
    node_type = str(node.get("type") or "Intermediate Events")
    logic_gate = str(node.get("logic_gate") or "").strip().upper()
    treatment = str(node.get("treatment") or "")
    evidence = str(node.get("evidence") or "")

    children_raw = node.get("children", [])
    if not isinstance(children_raw, list):
        children_raw = []

    normalized_children: List[Dict[str, Any]] = []
    for child in children_raw:
        normalized_children.append(
            _normalize_node(
                child,
                fix_counter=fix_counter,
                metric_counter=metric_counter,
                covered_codes=covered_codes,
                is_root=False,
            )
        )

    if is_root and node_type != "Top Event":
        node_type = "Top Event"
        fix_counter.top_event_fixes += 1

    if (not is_root) and node_type == "Top Event":
        node_type = "Intermediate Events"
        fix_counter.top_event_fixes += 1

    is_leaf = len(normalized_children) == 0
    if is_leaf and node_type != "Basic Events":
        node_type = "Basic Events"
        fix_counter.leaf_type_fixes += 1

    if logic_gate not in _VALID_GATES:
        logic_gate = "OR"
        fix_counter.logic_gate_fixes += 1

    if evidence.strip():
        evidence = f"{evidence.strip()}"
        fix_counter.evidence_fixes += 1

    if node_type == "Basic Events":
        metric_counter.basic_event_total += 1
        if evidence.strip():
            metric_counter.basic_event_with_evidence += 1

    if treatment.strip() == _PLACEHOLDER_TREATMENT:
        metric_counter.placeholder_nodes += 1

    for code in _extract_codes(label):
        covered_codes.add(code)

    primary_code = _extract_primary_code(label)
    reference_code = _normalize_code(str(node.get("_reference_code") or ""))
    if not reference_code:
        reference_code = primary_code

    return {
        "label": label,
        "type": node_type,
        "logic_gate": logic_gate,
        "children": normalized_children,
        "treatment": treatment,
        "evidence": evidence,
        "_normalized_code": primary_code,
        "_normalized_label": _label_without_code(label),
        "_is_reference": bool(node.get("_is_reference", False)),
        "_reference_code": reference_code,
    }


def _walk_nodes(
    node: Dict[str, Any],
    parent: Optional[Dict[str, Any]] = None,
    child_index: int = -1,
    path: str = "root",
) -> Iterable[Dict[str, Any]]:
    yield {
        "node": node,
        "parent": parent,
        "child_index": child_index,
        "path": path,
    }

    children = node.get("children", [])
    if not isinstance(children, list):
        return

    for idx, child in enumerate(children):
        if not isinstance(child, dict):
            continue
        next_path = f"{path}/{idx}:{str(child.get('label') or 'UNKNOWN')[:64]}"
        yield from _walk_nodes(child, parent=node, child_index=idx, path=next_path)


def _count_nodes(root: Dict[str, Any]) -> int:
    return sum(1 for _ in _walk_nodes(root))


def _node_completeness_score(node: Dict[str, Any], canonical_label: str) -> int:
    score = 0
    if canonical_label and str(node.get("label") or "").strip() == canonical_label:
        score += 1000
    score += len(node.get("children", [])) * 10
    if str(node.get("evidence") or "").strip():
        score += 5
    if str(node.get("treatment") or "").strip():
        score += 3
    if str(node.get("type") or "") == "Top Event":
        score += 1
    return score


def _build_reference_node(code: str, canonical_label: str, normalized_label: str) -> Dict[str, Any]:
    label = str(canonical_label or code or "UNKNOWN")
    return {
        "label": label,
        "type": "Basic Events",
        "logic_gate": "OR",
        "children": [],
        "treatment": "",
        "evidence": "",
        "_normalized_code": code,
        "_normalized_label": normalized_label,
        "_is_reference": True,
        "_reference_code": code,
    }


def _copy_event_payload(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    target["label"] = str(source.get("label") or "UNKNOWN")
    target["type"] = str(source.get("type") or "Intermediate Events")
    target["logic_gate"] = str(source.get("logic_gate") or "OR")
    target["children"] = copy.deepcopy(source.get("children") if isinstance(source.get("children"), list) else [])
    target["treatment"] = str(source.get("treatment") or "")
    target["evidence"] = str(source.get("evidence") or "")
    target["_normalized_code"] = str(source.get("_normalized_code") or "")
    target["_normalized_label"] = str(source.get("_normalized_label") or "")
    target["_is_reference"] = bool(source.get("_is_reference", False))
    target["_reference_code"] = str(source.get("_reference_code") or "")


def _node_text_blob(node: Dict[str, Any]) -> str:
    return " ".join(
        str(node.get(key) or "")
        for key in ("label", "evidence", "treatment")
    ).lower()


def _contains_any_keyword(text: str, keywords: Tuple[str, ...]) -> bool:
    return any(keyword.lower() in text for keyword in keywords)


def _has_self_recursive_code(node: Dict[str, Any]) -> bool:
    parent_code = _normalize_code(str(node.get("_normalized_code") or ""))
    if not parent_code:
        return False

    children = node.get("children", [])
    if not isinstance(children, list):
        return False

    for child in children:
        if not isinstance(child, dict):
            continue
        child_code = _normalize_code(str(child.get("_normalized_code") or ""))
        if child_code and child_code == parent_code:
            return True
    return False


def _enforce_and_gate_semantics(tree: Dict[str, Any], auto_downgrade: bool) -> Dict[str, Any]:
    checked = 0
    downgraded = 0
    warnings: List[str] = []

    for entry in _walk_nodes(tree):
        node = entry["node"]
        logic_gate = str(node.get("logic_gate") or "").upper()
        children = node.get("children", [])
        if logic_gate != "AND" or not isinstance(children, list) or len(children) < 2:
            continue

        checked += 1
        text_blob = _node_text_blob(node)
        has_joint_signal = _contains_any_keyword(text_blob, _AND_JOINT_KEYWORDS)
        has_sequence_signal = _contains_any_keyword(text_blob, _AND_SEQUENCE_KEYWORDS)
        has_self_recursive = _has_self_recursive_code(node)

        reasons: List[str] = []
        if has_self_recursive:
            reasons.append("self_recursive_code")
        if has_sequence_signal:
            reasons.append("sequence_instruction")
        if not has_joint_signal:
            reasons.append("missing_joint_necessity_signal")

        if not reasons:
            continue

        warnings.append(f"{entry['path']}|{'/'.join(reasons)}")
        if auto_downgrade:
            node["logic_gate"] = "OR"
            downgraded += 1

    return {
        "and_gate_checked": checked,
        "and_gate_downgraded": downgraded,
        "and_gate_warning_count": len(warnings),
        "and_gate_warnings": warnings,
    }


def _compute_entity_reference_coverage(tree: Dict[str, Any]) -> Tuple[set[str], set[str]]:
    entity_codes: set[str] = set()
    reference_codes: set[str] = set()

    for entry in _walk_nodes(tree):
        node = entry["node"]
        code = _normalize_code(str(node.get("_normalized_code") or ""))
        if not code:
            code = _extract_primary_code(str(node.get("label") or ""))
        if not code:
            continue

        if bool(node.get("_is_reference", False)):
            reference_codes.add(code)
        else:
            entity_codes.add(code)

    return entity_codes, reference_codes


def _normalize_and_merge_duplicates(
    tree: Dict[str, Any],
    canonical_code_to_fault: Dict[str, str],
    merge_mode: str,
) -> Tuple[Dict[str, Any], _MergeCounter, List[Dict[str, Any]]]:
    merge_counter = _MergeCounter()
    code_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for entry in _walk_nodes(tree):
        node = entry["node"]
        code = _normalize_code(str(node.get("_normalized_code") or ""))
        if not code:
            continue
        node["_normalized_code"] = code
        code_groups[code].append(entry)

    duplicate_patterns: List[Dict[str, Any]] = []

    for code, entries in code_groups.items():
        original_labels = sorted({str(entry["node"].get("label") or "") for entry in entries})
        if len(original_labels) > 1:
            merge_counter.same_code_multi_label_count += len(original_labels) - 1

        canonical_label = str(canonical_code_to_fault.get(code) or "").strip()
        if canonical_label:
            for entry in entries:
                entry["node"]["label"] = canonical_label
                entry["node"]["_normalized_label"] = _label_without_code(canonical_label)

        if len(entries) <= 1:
            continue

        merge_counter.duplicate_nodes_detected += len(entries) - 1

        scored_entries = sorted(
            entries,
            key=lambda entry: _node_completeness_score(entry["node"], canonical_label),
            reverse=True,
        )
        best_entry = scored_entries[0]
        anchor_entry = entries[0]
        canonical_node = anchor_entry["node"]

        if merge_mode == "normalize_merge" and best_entry["node"] is not canonical_node:
            _copy_event_payload(canonical_node, best_entry["node"])

        if canonical_label:
            canonical_node["label"] = canonical_label
            canonical_node["_normalized_label"] = _label_without_code(canonical_label)
        canonical_node["_is_reference"] = False
        canonical_node["_reference_code"] = ""

        duplicate_patterns.append(
            {
                "code": code,
                "count": len(entries),
                "labels": original_labels,
            }
        )

        if merge_mode != "normalize_merge":
            continue

        for entry in entries[1:]:
            parent = entry["parent"]
            idx = entry["child_index"]
            if parent is None or idx < 0:
                continue

            collapsed_node_count = _count_nodes(entry["node"])

            reference_node = _build_reference_node(
                code=code,
                canonical_label=canonical_node.get("label", ""),
                normalized_label=canonical_node.get("_normalized_label", ""),
            )
            children = parent.get("children", [])
            if not isinstance(children, list) or idx >= len(children):
                continue

            children[idx] = reference_node
            merge_counter.duplicate_nodes_merged += 1
            merge_counter.reference_node_count += 1
            # Keep accurate node accounting: an entire subtree is replaced by one reference node.
            merge_counter.subtree_nodes_collapsed += max(0, collapsed_node_count - 1)

    return tree, merge_counter, duplicate_patterns


def validate_and_normalize_tree(
    tree: Dict[str, Any],
    expected_fault_codes: Iterable[str],
    canonical_code_to_fault: Optional[Dict[str, str]] = None,
    merge_mode: str = "normalize_merge",
    and_gate_auto_downgrade: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    fix_counter = _FixCounter()
    metric_counter = _MetricCounter()
    covered_codes: set = set()

    normalized_tree = _normalize_node(
        copy.deepcopy(tree),
        fix_counter=fix_counter,
        metric_counter=metric_counter,
        covered_codes=covered_codes,
        is_root=True,
    )

    expected = {_normalize_code(code) for code in expected_fault_codes if str(code or "").strip()}
    expected_total = len(expected)
    covered_count_any = len([code for code in expected if code in covered_codes])

    canonical_map: Dict[str, str] = {}
    for code, label in (canonical_code_to_fault or {}).items():
        normalized = _normalize_code(code)
        if not normalized:
            continue
        canonical_map[normalized] = str(label or "").strip()

    nodes_before_merge = _count_nodes(normalized_tree)
    normalized_tree, merge_counter, duplicate_patterns = _normalize_and_merge_duplicates(
        normalized_tree,
        canonical_code_to_fault=canonical_map,
        merge_mode=str(merge_mode or "normalize_merge"),
    )
    and_gate_profile = _enforce_and_gate_semantics(
        normalized_tree,
        auto_downgrade=bool(and_gate_auto_downgrade),
    )
    entity_covered_codes, reference_covered_codes = _compute_entity_reference_coverage(normalized_tree)
    reference_only_codes = sorted(reference_covered_codes - entity_covered_codes)
    covered_count = len([code for code in expected if code in entity_covered_codes])

    nodes_after_merge = max(0, nodes_before_merge - merge_counter.subtree_nodes_collapsed)

    fault_code_coverage_rate = 1.0 if expected_total == 0 else (covered_count / expected_total)
    evidence_fill_rate = (
        1.0
        if metric_counter.basic_event_total == 0
        else (metric_counter.basic_event_with_evidence / metric_counter.basic_event_total)
    )
    placeholder_rate = (
        0.0
        if expected_total == 0
        else (metric_counter.placeholder_nodes / expected_total)
    )

    metrics = {
        "fault_code_coverage_rate": fault_code_coverage_rate,
        "basic_event_evidence_fill_rate": evidence_fill_rate,
        "placeholder_rate": placeholder_rate,
        "fault_code_expected": expected_total,
        "fault_code_covered": covered_count,
        "fault_code_covered_any": covered_count_any,
        "fault_code_covered_entity": covered_count,
        "fault_code_covered_reference": len([code for code in expected if code in reference_covered_codes]),
        "reference_only_codes": reference_only_codes,
        "basic_event_total": metric_counter.basic_event_total,
        "basic_event_with_evidence": metric_counter.basic_event_with_evidence,
        "placeholder_nodes": metric_counter.placeholder_nodes,
        "merge_mode": str(merge_mode or "normalize_merge"),
        "nodes_before_merge": nodes_before_merge,
        "nodes_after_merge": nodes_after_merge,
        "duplicate_nodes_detected": merge_counter.duplicate_nodes_detected,
        "duplicate_nodes_merged": merge_counter.duplicate_nodes_merged,
        "reference_node_count": merge_counter.reference_node_count,
        "same_code_multi_label_count": merge_counter.same_code_multi_label_count,
        "subtree_nodes_collapsed": merge_counter.subtree_nodes_collapsed,
        "cross_path_duplicate_patterns": duplicate_patterns,
        "and_gate_auto_downgrade": bool(and_gate_auto_downgrade),
        "and_gate_checked": and_gate_profile["and_gate_checked"],
        "and_gate_downgraded": and_gate_profile["and_gate_downgraded"],
        "and_gate_warning_count": and_gate_profile["and_gate_warning_count"],
        "and_gate_warnings": and_gate_profile["and_gate_warnings"],
        "fixes": {
            "logic_gate_fixes": fix_counter.logic_gate_fixes,
            "leaf_type_fixes": fix_counter.leaf_type_fixes,
            "evidence_fixes": fix_counter.evidence_fixes,
            "top_event_fixes": fix_counter.top_event_fixes,
        },
    }

    return normalized_tree, metrics


def validate_tree_shape(tree: Dict[str, Any]) -> Dict[str, Any]:
    """Structural guard for expected top-level tree schema."""

    if not isinstance(tree, dict):
        raise ValueError("fault tree must be a dict")
    if "label" not in tree:
        raise ValueError("fault tree missing root label")
    if "children" not in tree:
        raise ValueError("fault tree missing children")
    return tree
