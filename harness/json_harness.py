from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional, Tuple, Type, Union

from ..audit import emit_audit_event, summarize_text


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.IGNORECASE | re.DOTALL)
_OUTER_JSON_RE = re.compile(r"(\{[\s\S]*\}|\[[\s\S]*\])")


class JsonHarnessError(ValueError):
    pass


class JsonHarnessExhaustedError(JsonHarnessError):
    pass


ExpectedType = Union[Type[Any], Tuple[Type[Any], ...]]

_JSON_RETRY_HINT = (
    "你的上一次输出不是合法 JSON。请严格检查："
    "①不要在 JSON 前后输出任何解释文字；"
    "②不要使用 ```json``` 代码块；"
    "③确保所有字符串正确转义；"
    "④只输出一个合法的 JSON 对象。"
    "请重新输出："
)

_DICT_ONLY_HINT = "输出必须是一个 JSON 字典对象，不是数组。请重新输出："


def parse_json_with_fallbacks(raw_text: str) -> Any:
    text = str(raw_text or "").strip()
    if not text:
        raise JsonHarnessError("empty json text")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fence_match = _FENCE_RE.match(text)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    outer_match = _OUTER_JSON_RE.search(text)
    if outer_match:
        candidate = outer_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    raise JsonHarnessError("unable to parse valid json after fallback strategies")


def run_json_harness(
    llm_call: Callable[[str, str], str],
    user_prompt: str,
    system_prompt: str,
    expected_type: Optional[ExpectedType] = None,
    short_prompt: Optional[str] = None,
    trace_id: str = "",
    stage_name: str = "json_harness",
    audit_config: Any = None,
    prompt_trace: Optional[list[dict[str, Any]]] = None,
) -> Any:
    """Execute LLM JSON generation with parse and type-retry guards.

    Retry policy:
    1) Parse failures trigger up to 2 prompt-injection retries.
       On retry the `short_prompt` (if provided) is used instead of the full
       `user_prompt`, preventing context-window inflation when the original
       prompt contains large RAG chunks.
    2) If `expected_type` is not met, trigger one additional type-specific retry.
    """

    base_prompt = str(user_prompt)
    parse_retry_used = 0
    max_parse_retries = 2

    if prompt_trace is not None:
        prompt_trace.append(
            {
                "stage": stage_name,
                "phase": "initial",
                "systemPrompt": system_prompt,
                "userPrompt": base_prompt,
            }
        )
    raw = llm_call(base_prompt, system_prompt)
    emit_audit_event(
        audit_config,
        trace_id,
        stage_name,
        "json_first_response",
        rawSummary=summarize_text(audit_config, raw),
        promptSummary=summarize_text(audit_config, base_prompt),
    )

    while True:
        try:
            parsed = parse_json_with_fallbacks(raw)
            emit_audit_event(
                audit_config,
                trace_id,
                stage_name,
                "json_parse_success",
                parseRetries=parse_retry_used,
                parsedType=type(parsed).__name__,
            )
            break
        except JsonHarnessError as exc:
            if parse_retry_used >= max_parse_retries:
                emit_audit_event(
                    audit_config,
                    trace_id,
                    stage_name,
                    "json_parse_exhausted",
                    level="error",
                    parseRetries=parse_retry_used,
                    error=str(exc),
                    rawSummary=summarize_text(audit_config, raw),
                )
                raise JsonHarnessExhaustedError(
                    f"json parse failed after retries: {exc}"
                ) from exc
            parse_retry_used += 1
            emit_audit_event(
                audit_config,
                trace_id,
                stage_name,
                "json_parse_retry",
                level="warn",
                retry=parse_retry_used,
                maxRetries=max_parse_retries,
                error=str(exc),
            )
            retry_base = short_prompt if short_prompt else base_prompt
            retry_prompt = f"{retry_base}\n\n{_JSON_RETRY_HINT}"
            if prompt_trace is not None:
                prompt_trace.append(
                    {
                        "stage": stage_name,
                        "phase": f"parse-retry-{parse_retry_used}",
                        "systemPrompt": system_prompt,
                        "userPrompt": retry_prompt,
                    }
                )
            raw = llm_call(retry_prompt, system_prompt)
            emit_audit_event(
                audit_config,
                trace_id,
                stage_name,
                "json_retry_response",
                retry=parse_retry_used,
                rawSummary=summarize_text(audit_config, raw),
            )

    if expected_type is None or isinstance(parsed, expected_type):
        return parsed

    emit_audit_event(
        audit_config,
        trace_id,
        stage_name,
        "json_type_retry",
        level="warn",
        expectedType=(
            ",".join(tp.__name__ for tp in expected_type)
            if isinstance(expected_type, tuple)
            else expected_type.__name__
        ),
        parsedType=type(parsed).__name__,
    )

    type_retry_prompt = f"{base_prompt}\n\n{_DICT_ONLY_HINT}"
    if prompt_trace is not None:
        prompt_trace.append(
            {
                "stage": stage_name,
                "phase": "type-retry",
                "systemPrompt": system_prompt,
                "userPrompt": type_retry_prompt,
            }
        )
    type_retry_raw = llm_call(type_retry_prompt, system_prompt)
    emit_audit_event(
        audit_config,
        trace_id,
        stage_name,
        "json_type_retry_response",
        rawSummary=summarize_text(audit_config, type_retry_raw),
    )

    try:
        type_retry_parsed = parse_json_with_fallbacks(type_retry_raw)
    except JsonHarnessError as exc:
        emit_audit_event(
            audit_config,
            trace_id,
            stage_name,
            "json_type_retry_parse_failed",
            level="error",
            error=str(exc),
        )
        raise JsonHarnessExhaustedError(
            f"json parse failed after type-retry: {exc}"
        ) from exc

    if expected_type is not None and not isinstance(type_retry_parsed, expected_type):
        expected_name = (
            ",".join(tp.__name__ for tp in expected_type)
            if isinstance(expected_type, tuple)
            else expected_type.__name__
        )
        emit_audit_event(
            audit_config,
            trace_id,
            stage_name,
            "json_type_mismatch_after_retry",
            level="error",
            expectedType=expected_name,
            parsedType=type(type_retry_parsed).__name__,
        )
        raise JsonHarnessExhaustedError(
            f"json type mismatch after type-retry: expected={expected_name} got={type(type_retry_parsed).__name__}"
        )

    emit_audit_event(
        audit_config,
        trace_id,
        stage_name,
        "json_type_retry_success",
        parsedType=type(type_retry_parsed).__name__,
    )

    return type_retry_parsed
