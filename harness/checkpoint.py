from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class CheckpointRecord:
    code: str
    status: str
    tree: Optional[Dict[str, Any]]
    error: str
    updated_at: str


class CheckpointStore:
    """Per-code checkpoint store for phase5 stage4 generation."""

    def __init__(self, base_dir: str) -> None:
        self._base = Path(base_dir)

    @staticmethod
    def derive_checkpoint_key(docs_context: str, canonical_blob: str = "") -> str:
        """Derive a stable cache key from the document context and Stage1 outputs.

        Including ``canonical_blob`` (a deterministic serialisation of the
        canonical_code_to_fault mapping) ensures that any change in Stage1's
        canonical labels invalidates previously cached Stage4 subtrees, preventing
        "top-label aligned, internals stale" inconsistencies.
        """
        combined = docs_context + "\x00" + canonical_blob
        digest = hashlib.sha256(combined.encode("utf-8")).hexdigest()
        return digest[:16]

    @staticmethod
    def _safe_code_name(code: str) -> str:
        safe = "".join(ch if ch.isalnum() or ch in {"-", "_", "(", ")"} else "_" for ch in str(code))
        return safe.strip("_") or "unknown_code"

    @staticmethod
    def _utc_timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    def load(self, key: str, code: str) -> Optional[CheckpointRecord]:
        path = self._base / key / f"{self._safe_code_name(code)}.json"
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return CheckpointRecord(
            code=str(payload.get("code", code)),
            status=str(payload.get("status", "")),
            tree=payload.get("tree") if isinstance(payload.get("tree"), dict) else None,
            error=str(payload.get("error", "")),
            updated_at=str(payload.get("updated_at", "")),
        )

    def save(self, key: str, code: str, payload: Dict[str, Any]) -> None:
        path = self._base / key
        path.mkdir(parents=True, exist_ok=True)
        output = path / f"{self._safe_code_name(code)}.json"
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def save_ok(self, key: str, code: str, tree: Dict[str, Any]) -> None:
        self.save(
            key,
            code,
            {
                "code": code,
                "status": "ok",
                "tree": tree,
                "error": "",
                "updated_at": self._utc_timestamp(),
            },
        )

    def save_failed(self, key: str, code: str, error: str) -> None:
        self.save(
            key,
            code,
            {
                "code": code,
                "status": "failed",
                "error": str(error),
                "updated_at": self._utc_timestamp(),
            },
        )
