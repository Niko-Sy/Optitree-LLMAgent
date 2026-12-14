#!/usr/bin/env python3
"""Convert merged fault-tree JSON to backend-ingest graph JSON.

Input:
  - run_pipeline.py generated JSON (contains summary + final_tree), or
  - a plain tree node object with label/type/logic_gate/children.

Output:
  - rootId + nodes + edges (canvas/backend API style), and
  - db_payload with snake_case fields aligned to DB table columns.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


FAULT_CODE_RE = re.compile(r"[A-Za-z]\d{5}(?:\s*[（(][A-Za-z][)）])?")  # matches F01611 and F01611(A)


def normalize_code_token(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "")).upper()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class IdFactory:
    def __init__(self) -> None:
        self._stamp = int(time.time() * 1000) % 10_000_000_000
        self._node_seq = 0
        self._gate_seq = 0
        self._edge_seq = 0

    def node_id(self) -> str:
        self._node_seq += 1
        return f"node_{self._stamp:010d}_{self._node_seq:04d}"

    def gate_id(self) -> str:
        self._gate_seq += 1
        return f"gate_{self._stamp:010d}_{self._gate_seq:04d}"

    def edge_id(self) -> str:
        self._edge_seq += 1
        return f"e_{self._stamp:010d}_{self._edge_seq:04d}"


def normalize_gate(raw_value: Any, warnings: List[str]) -> str:
    text = str(raw_value if raw_value is not None else "").strip().upper()
    if text in {"AND", "OR", "NOT"}:
        return text
    if text == "XOR":
        warnings.append("logic_gate XOR is not supported by backend CHECK constraint, mapped to OR")
        return "OR"
    if text not in {"", "NONE", "NULL", "N/A", "-", "BASIC"}:
        warnings.append(f"unexpected logic_gate '{text}', mapped to OR")
    return "OR"


def extract_tree(input_obj: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if not isinstance(input_obj, dict):
        raise ValueError("Input JSON root must be an object")

    if isinstance(input_obj.get("final_tree"), dict):
        summary = input_obj.get("summary") if isinstance(input_obj.get("summary"), dict) else {}
        return input_obj["final_tree"], summary

    if "label" in input_obj and isinstance(input_obj.get("children", []), list):
        return input_obj, {}

    raise ValueError("Input JSON does not contain 'final_tree' or a valid tree object")


def safe_text(value: Any) -> str:
    return str(value if value is not None else "").strip()


def map_event_type(raw_type: Any, is_root: bool, has_children: bool) -> str:
    if is_root:
        return "topEvent"

    text = safe_text(raw_type).lower()
    if "basic" in text or "基本" in text or "底事件" in text:
        return "basicEvent"
    if "top" in text or "顶" in text:
        return "topEvent"
    if text:
        return "midEvent"
    return "midEvent" if has_children else "basicEvent"


def truncate_name(name: str, max_len: int, warnings: List[str]) -> str:
    if len(name) <= max_len:
        return name
    warnings.append(f"node name length {len(name)} exceeds {max_len}, truncated")
    return name[:max_len]


class FaultTreeConverter:
    def __init__(
        self,
        project_id: str,
        max_name_length: int = 60,
        x_gap: float = 280.0,
        y_gap: float = 120.0,
        include_layout: bool = True,
    ) -> None:
        if not project_id:
            raise ValueError("project_id cannot be empty")
        if len(project_id) > 32:
            raise ValueError("project_id length must be <= 32")

        self.project_id = project_id
        self.max_name_length = max_name_length
        self.x_gap = x_gap
        self.y_gap = y_gap
        self.include_layout = include_layout

        self.id_factory = IdFactory()
        self.warnings: List[str] = []
        self.nodes: List[Dict[str, Any]] = []
        self.edges: List[Dict[str, Any]] = []
        self.db_nodes: List[Dict[str, Any]] = []
        self.db_edges: List[Dict[str, Any]] = []
        self.depth_buckets: Dict[int, List[str]] = defaultdict(list)
        self._node_index_by_id: Dict[str, int] = {}
        self._db_node_index_by_id: Dict[str, int] = {}

    def convert(self, tree_root: Dict[str, Any], source_summary: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        root_id = self._convert_event_node(tree_root, is_root=True, depth=0, ancestor_codes=set())
        if self.include_layout:
            self._apply_layout()

        result = {
            "rootId": root_id,
            "nodes": self.nodes,
            "edges": self.edges,
            "db_payload": {
                "fault_tree_nodes": self.db_nodes,
                "fault_tree_edges": self.db_edges,
            },
            "meta": {
                "projectId": self.project_id,
                "generatedAt": utc_now_iso(),
                "sourceSummary": source_summary or {},
                "nodeCount": len(self.nodes),
                "edgeCount": len(self.edges),
                "warnings": self.warnings,
            },
        }
        return result

    def _convert_event_node(
        self,
        src_node: Dict[str, Any],
        is_root: bool,
        depth: int,
        ancestor_codes: Optional[set[str]] = None,
    ) -> str:
        if not isinstance(src_node, dict):
            raise ValueError("Each tree node must be an object")

        code_path = set(ancestor_codes or set())

        raw_name = safe_text(src_node.get("label"))
        if not raw_name:
            raw_name = "未命名节点"
            self.warnings.append("encountered empty label, filled with '未命名节点'")
        name = truncate_name(raw_name, self.max_name_length, self.warnings)

        event_id_match = FAULT_CODE_RE.search(raw_name)
        event_id = event_id_match.group(0).upper() if event_id_match else None
        normalized_code = normalize_code_token(src_node.get("_normalized_code") or event_id)

        children = src_node.get("children")
        child_nodes = children if isinstance(children, list) else []
        if normalized_code and normalized_code in code_path:
            # Break a potential event-level cycle by degrading to a terminal node.
            child_nodes = []
            self.warnings.append(f"referenceCyclePrevented code={normalized_code}")

        has_children = bool(child_nodes)
        event_type = map_event_type(src_node.get("type"), is_root=is_root, has_children=has_children)

        treatment = safe_text(src_node.get("treatment"))
        evidence = safe_text(src_node.get("evidence"))
        description = evidence or None
        investigate_method = treatment or None

        node_id = self.id_factory.node_id()
        node_obj = {
            "id": node_id,
            "projectId": self.project_id,
            "type": event_type,
            "name": name,
            "x": 0.0,
            "y": 0.0,
            "width": 140.0,
            "height": 60.0,
            "probability": None,
            "gateType": None,
            "eventId": event_id,
            "description": description,
            "errorLevel": None,
            "priority": 0,
            "showProbability": False,
            "rules": [],
            "investigateMethod": investigate_method,
            "documents": [],
            "transfer": None,
        }
        self._append_node(node_obj, depth)

        if not has_children:
            return node_id

        gate_type = normalize_gate(src_node.get("logic_gate"), self.warnings)
        gate_id = self._create_gate(gate_type=gate_type, depth=depth + 1)
        self._append_edge(from_id=node_id, to_id=gate_id)

        for child in child_nodes:
            if not isinstance(child, dict):
                self.warnings.append("non-object child encountered and skipped")
                continue
            next_code_path = set(code_path)
            if normalized_code:
                next_code_path.add(normalized_code)
            child_id = self._convert_event_node(
                child,
                is_root=False,
                depth=depth + 2,
                ancestor_codes=next_code_path,
            )
            self._append_edge(from_id=gate_id, to_id=child_id)

        return node_id

    def _create_gate(self, gate_type: str, depth: int) -> str:
        gate_id = self.id_factory.gate_id()
        gate_obj = {
            "id": gate_id,
            "projectId": self.project_id,
            "type": "gate",
            "name": gate_type,
            "x": 0.0,
            "y": 0.0,
            "width": 140.0,
            "height": 60.0,
            "probability": None,
            "gateType": gate_type,
            "eventId": None,
            "description": None,
            "errorLevel": None,
            "priority": 0,
            "showProbability": False,
            "rules": [],
            "investigateMethod": None,
            "documents": [],
            "transfer": None,
        }
        self._append_node(gate_obj, depth)
        return gate_id

    def _append_node(self, node_obj: Dict[str, Any], depth: int) -> None:
        node_id = node_obj["id"]
        self._node_index_by_id[node_id] = len(self.nodes)
        self.nodes.append(node_obj)
        self.depth_buckets[depth].append(node_id)

        db_node_obj = {
            "id": node_obj["id"],
            "project_id": node_obj["projectId"],
            "type": node_obj["type"],
            "name": node_obj["name"],
            "x": node_obj["x"],
            "y": node_obj["y"],
            "width": node_obj["width"],
            "height": node_obj["height"],
            "probability": node_obj["probability"],
            "gate_type": node_obj["gateType"],
            "event_id": node_obj["eventId"],
            "description": node_obj["description"],
            "error_level": node_obj["errorLevel"],
            "priority": node_obj["priority"],
            "show_probability": node_obj["showProbability"],
            "rules": node_obj["rules"],
            "investigate_method": node_obj["investigateMethod"],
            "documents": node_obj["documents"],
            "transfer": node_obj["transfer"],
        }
        self._db_node_index_by_id[node_id] = len(self.db_nodes)
        self.db_nodes.append(db_node_obj)

    def _append_edge(self, from_id: str, to_id: str) -> None:
        edge_id = self.id_factory.edge_id()

        edge_obj = {
            "id": edge_id,
            "from": from_id,
            "to": to_id,
        }
        self.edges.append(edge_obj)

        db_edge_obj = {
            "id": edge_id,
            "project_id": self.project_id,
            "from_node_id": from_id,
            "to_node_id": to_id,
        }
        self.db_edges.append(db_edge_obj)

    def _apply_layout(self) -> None:
        for depth in sorted(self.depth_buckets.keys()):
            ids = self.depth_buckets[depth]
            for rank, node_id in enumerate(ids):
                x = float(depth) * self.x_gap
                y = float(rank) * self.y_gap
                node_idx = self._node_index_by_id[node_id]
                db_idx = self._db_node_index_by_id[node_id]

                self.nodes[node_idx]["x"] = x
                self.nodes[node_idx]["y"] = y
                self.db_nodes[db_idx]["x"] = x
                self.db_nodes[db_idx]["y"] = y


def default_project_id() -> str:
    stamp = int(time.time() * 1000) % 10_000_000_000
    return f"proj_{stamp:010d}"


def resolve_project_id(project_id: str = "") -> str:
    text = str(project_id or "").strip()
    if text:
        sanitized = re.sub(r"[^A-Za-z0-9_-]", "_", text).strip("_")
        if not sanitized:
            sanitized = default_project_id()
    else:
        sanitized = default_project_id()

    if len(sanitized) <= 32:
        return sanitized

    digest = hashlib.sha1(sanitized.encode("utf-8")).hexdigest()[:8]
    prefix_len = 32 - 9
    return f"{sanitized[:prefix_len]}_{digest}"


def convert_fault_tree_for_backend(
    tree_root: Dict[str, Any],
    project_id: str = "",
    source_summary: Optional[Dict[str, Any]] = None,
    max_name_length: int = 60,
    x_gap: float = 280.0,
    y_gap: float = 120.0,
    include_layout: bool = True,
) -> Dict[str, Any]:
    if not isinstance(tree_root, dict):
        raise ValueError("tree_root must be an object")

    converter = FaultTreeConverter(
        project_id=resolve_project_id(project_id),
        max_name_length=max(1, int(max_name_length)),
        x_gap=float(x_gap),
        y_gap=float(y_gap),
        include_layout=bool(include_layout),
    )
    return converter.convert(tree_root=tree_root, source_summary=source_summary or {})


def default_output_path(input_path: Path) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_name = f"backend_graph_{ts}.json"
    return input_path.parent / out_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert merged fault-tree JSON to backend-ingest graph JSON",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to merged_fault_tree JSON or plain tree JSON",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Output JSON path. Default: same directory as input",
    )
    parser.add_argument(
        "--project-id",
        default="",
        help="Project ID used by backend tables, max length 32",
    )
    parser.add_argument(
        "--max-name-length",
        type=int,
        default=60,
        help="Truncate node name to this length (backend name column limit)",
    )
    parser.add_argument(
        "--x-gap",
        type=float,
        default=280.0,
        help="Horizontal spacing for generated layout",
    )
    parser.add_argument(
        "--y-gap",
        type=float,
        default=120.0,
        help="Vertical spacing for generated layout",
    )
    parser.add_argument(
        "--disable-layout",
        action="store_true",
        help="Keep all x/y as 0 instead of assigning layered layout",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_path = Path(args.output).expanduser().resolve() if args.output else default_output_path(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    tree_root, source_summary = extract_tree(payload)

    project_id = resolve_project_id(args.project_id)
    converter = FaultTreeConverter(
        project_id=project_id,
        max_name_length=max(1, int(args.max_name_length)),
        x_gap=float(args.x_gap),
        y_gap=float(args.y_gap),
        include_layout=not args.disable_layout,
    )
    converted = converter.convert(tree_root=tree_root, source_summary=source_summary)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)

    print(f"[done] output: {output_path}")
    print(f"[done] project_id: {project_id}")
    print(f"[done] nodes={len(converted['nodes'])}, edges={len(converted['edges'])}")
    print(f"[done] warnings={len(converted['meta'].get('warnings', []))}")


if __name__ == "__main__":
    main()
