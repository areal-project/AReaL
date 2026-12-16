# SPDX-License-Identifier: Apache-2.0

"""Match SWE concat histories after Arena serializes assistant messages."""

import json


def _ordered_arguments(raw: str) -> str | None:
    """Sort keys only when decoding preserves every argument exactly."""
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            return None
        # Accept the SDK's compact and spaced encodings. This check also rejects
        # duplicate keys, lossy numeric conversions and non-finite values.
        if raw != json.dumps(
            obj, ensure_ascii=False, allow_nan=False
        ) and raw != json.dumps(
            obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ):
            return None
        return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)
    except (ValueError, RecursionError):
        return None


class NormalizeOrderedToolArguments:
    """Keep unrecognized wire arguments verbatim for exact prefix comparison."""

    def __call__(self, messages: list[dict]) -> list[dict]:
        for message in messages:
            if message.get("role") != "assistant" or not message.get("tool_calls"):
                continue
            message.setdefault("content", "")
            for call in message["tool_calls"]:
                function = call.get("function") if isinstance(call, dict) else None
                if isinstance(function, dict) and isinstance(
                    function.get("arguments"), str
                ):
                    raw = function["arguments"]
                    function["arguments"] = _ordered_arguments(raw) or raw
        return messages


def _matches_history(parent: list[dict], child: list[dict]) -> bool:
    """Arena may omit assistant reasoning when it echoes the conversation."""
    if len(parent) > len(child):
        return False
    reasoning_fields = {"reasoning_content", "thinking"}
    for previous, current in zip(parent, child):
        if previous == current:
            continue
        if not isinstance(previous, dict) or not isinstance(current, dict):
            return False
        if previous.get("role") != "assistant" or current.get("role") != "assistant":
            return False
        # Only omissions are safe. A supplied value distinguishes retry siblings.
        omitted = reasoning_fields.difference(current)
        if {k: v for k, v in previous.items() if k not in omitted} != current:
            return False
    return True


def match_swe_tool_prefix(parent: list[dict], child: list[dict]) -> bool:
    """Allow normalized argument order only for the last, fully linked tool turn."""
    if _matches_history(parent, child):
        return True
    if not parent or len(parent) >= len(child):
        return False
    last = parent[-1]
    if not isinstance(last, dict) or last.get("role") != "assistant":
        return False
    calls = last.get("tool_calls")
    if (
        not isinstance(calls, list)
        or not calls
        or len(child) < len(parent) + len(calls)
    ):
        return False

    ordered = []
    ids = set()
    for index, call in enumerate(calls):
        if not isinstance(call, dict) or call.get("type") != "function":
            return False
        call_id = call.get("id")
        result = child[len(parent) + index]
        if not isinstance(call_id, str) or not call_id or call_id in ids:
            return False
        ids.add(call_id)
        if (
            not isinstance(result, dict)
            or result.get("role") != "tool"
            or result.get("tool_call_id") != call_id
        ):
            return False
        fn = call.get("function")
        if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), str):
            return False
        canonical = _ordered_arguments(fn["arguments"])
        if canonical is None:
            return False
        ordered.append({**call, "function": {**fn, "arguments": canonical}})
    view = [*parent[:-1], {**last, "tool_calls": ordered}]
    return _matches_history(view, child)
