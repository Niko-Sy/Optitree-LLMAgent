from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence


_LEVEL_ORDER = {
    "debug": 10,
    "info": 20,
    "warn": 30,
    "warning": 30,
    "error": 40,
}


def _resolve_audit_config(service_config: Any) -> Any:
    if service_config is None:
        return None
    if hasattr(service_config, "enabled") and hasattr(service_config, "level"):
        return service_config
    return getattr(service_config, "audit", None)


def _cfg_bool(service_config: Any, key: str, default: bool) -> bool:
    cfg = _resolve_audit_config(service_config)
    if cfg is None:
        return default
    return bool(getattr(cfg, key, default))


def _cfg_int(service_config: Any, key: str, default: int, minimum: int = 1) -> int:
    cfg = _resolve_audit_config(service_config)
    if cfg is None:
        return max(minimum, int(default))
    try:
        value = int(getattr(cfg, key, default))
    except (TypeError, ValueError):
        value = int(default)
    return max(minimum, value)


def _cfg_level(service_config: Any, default: str = "info") -> str:
    cfg = _resolve_audit_config(service_config)
    if cfg is None:
        return default
    value = str(getattr(cfg, "level", default) or default).strip().lower()
    if value not in _LEVEL_ORDER:
        return default
    return value


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value

    if isinstance(value, Mapping):
        output = {}
        for key, item in value.items():
            output[str(key)] = _json_safe(item)
        return output

    if isinstance(value, (set, frozenset)):
        return sorted(_json_safe(item) for item in value)

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]

    return str(value)


def should_emit_audit(service_config: Any, level: str = "info") -> bool:
    if _resolve_audit_config(service_config) is None:
        return False

    if not _cfg_bool(service_config, "enabled", True):
        return False

    target_level = str(level or "info").strip().lower()
    if target_level not in _LEVEL_ORDER:
        target_level = "info"

    configured = _cfg_level(service_config, default="info")
    return _LEVEL_ORDER[target_level] >= _LEVEL_ORDER[configured]


def summarize_text(service_config: Any, text: str) -> dict[str, Any]:
    raw = str(text or "")
    payload = {
        "length": len(raw),
        "sha1": hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12],
    }

    if _cfg_bool(service_config, "log_prompt_text", False):
        max_chars = _cfg_int(service_config, "text_max_chars", 1500, minimum=128)
        clipped = raw[:max_chars]
        payload["text"] = clipped
        payload["truncated"] = len(clipped) < len(raw)

    return payload


def summarize_list(service_config: Any, values: Iterable[Any]) -> dict[str, Any]:
    items = [str(item) for item in values]
    max_items = _cfg_int(service_config, "list_max_items", 200, minimum=1)
    preview = items[:max_items]
    return {
        "count": len(items),
        "items": preview,
        "truncated": len(preview) < len(items),
    }


def emit_audit_event(
    service_config: Any,
    trace_id: str,
    stage: str,
    event: str,
    level: str = "info",
    **fields: Any,
) -> None:
    if not should_emit_audit(service_config, level=level):
        return

    payload = {
        "ts": _now_utc_iso(),
        "type": "audit",
        "level": str(level or "info").strip().lower(),
        "traceId": str(trace_id or "").strip(),
        "stage": str(stage or "").strip(),
        "event": str(event or "").strip(),
    }

    for key, value in fields.items():
        payload[str(key)] = _json_safe(value)

    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
