# SPDX-License-Identifier: Apache-2.0
"""Tokenize messages or ATIF trajectories into pretokenized SFT records."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from ..contracts import DataRecord, JsonObject, identity, positive_int
from ..execution_utils import batches
from ..executor import BusinessFailure, TransientInfraError
from ..operator import DataOperator, OperatorContext, OperatorResult
from .ingest import (
    _is_encrypted_reasoning,
    atif_steps_to_messages,
)

_CHATML_ASSISTANT_RE = re.compile(
    r"<\|im_start\|>assistant\n(.*?<\|im_end\|>\n?)", re.DOTALL
)
_EMPTY_THINK_PREFIX = "<think>\n\n</think>\n\n"

_TOKENIZER_LOCK = threading.Lock()
_TOKENIZER_CACHE: dict[
    tuple[str, tuple[tuple[str, int, int], ...]], tuple[Any, bool]
] = {}


def _tokenizer_cache_stamp(resolved_path: str) -> tuple[tuple[str, int, int], ...]:
    path = Path(resolved_path)
    if not path.is_dir():
        return ()
    stamps: list[tuple[str, int, int]] = []
    for name in ("tokenizer_config.json", "tokenizer.json", "chat_template.jinja"):
        candidate = path / name
        if candidate.is_file():
            stat = candidate.stat()
            stamps.append((name, stat.st_mtime_ns, stat.st_size))
    return tuple(stamps)


def _load_tokenizer(resolved_path: str) -> tuple[Any, bool]:
    """Load and cache a HuggingFace tokenizer, applying swe_sft's training patch when supported."""
    cache_key = (resolved_path, _tokenizer_cache_stamp(resolved_path))
    with _TOKENIZER_LOCK:
        cached = _TOKENIZER_CACHE.get(cache_key)
        if cached is not None:
            return cached

        from transformers import AutoTokenizer

        from areal.dataset.swe_sft.tokenization import (
            _has_generation_tracking,
            _patch_chat_template_for_training,
        )

        tokenizer = AutoTokenizer.from_pretrained(resolved_path)
        try:
            _patch_chat_template_for_training(tokenizer)
        except ValueError:
            # Template revision is not one of swe_sft's exact patch targets;
            # leave it unmodified and rely on structural fallback masking below.
            pass
        has_native_tracking = _has_generation_tracking(
            getattr(tokenizer, "chat_template", None) or ""
        )
        entry = (tokenizer, has_native_tracking)
        _TOKENIZER_CACHE[cache_key] = entry
        return entry


def _lookup_dotted_field(data: Mapping[str, Any], field_path: str, label: str) -> Any:
    current: Any = data
    for part in field_path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise ValueError(f"Missing field {field_path!r} for {label}")
        current = current[part]
    return current


def _message_is_compaction(msg: Mapping[str, Any]) -> bool:
    if msg.get("role") == "compaction" or msg.get("type") == "compaction":
        return True
    return msg.get("is_compaction") is True or bool(msg.get("compaction"))


def _strip_encrypted_message_fields(
    msg: Mapping[str, Any], *, strip_thinking: bool
) -> JsonObject:
    """Normalize a raw chat message while always dropping encrypted/redacted reasoning."""
    cleaned: JsonObject = {"role": str(msg.get("role", ""))}

    raw_content = msg.get("content")
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if _is_encrypted_reasoning(item):
                    continue
                item_type = str(item.get("type", "")).lower()
                if item_type in {"thinking", "reasoning"}:
                    if not strip_thinking and isinstance(item.get("text"), str):
                        parts.append(f"<think>\n{item['text']}\n</think>")
                    continue
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        cleaned["content"] = (
            "\n".join(parts) if parts else (None if msg.get("tool_calls") else "")
        )
    else:
        cleaned["content"] = raw_content

    if cleaned["role"] == "assistant" and not strip_thinking:
        for key in ("reasoning_content", "reasoning"):
            raw_reasoning = msg.get(key)
            if raw_reasoning is None or _is_encrypted_reasoning(raw_reasoning):
                continue
            if isinstance(raw_reasoning, str) and raw_reasoning.strip():
                cleaned["reasoning_content"] = raw_reasoning
                break
            if isinstance(raw_reasoning, list):
                text_parts = [
                    str(block.get("text", "")).strip()
                    for block in raw_reasoning
                    if isinstance(block, Mapping)
                    and not _is_encrypted_reasoning(block)
                    and isinstance(block.get("text"), str)
                    and block.get("text", "").strip()
                ]
                if text_parts:
                    cleaned["reasoning_content"] = "\n".join(text_parts)
                    break

    raw_tcs = msg.get("tool_calls")
    if cleaned["role"] == "assistant" and isinstance(raw_tcs, list) and raw_tcs:
        normalized_tcs: list[JsonObject] = []
        for idx, tc in enumerate(raw_tcs, start=1):
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function")
            if isinstance(fn, Mapping):
                name = str(fn.get("name", ""))
                args = fn.get("arguments", "")
            else:
                name = str(tc.get("name") or tc.get("function_name") or "")
                args = tc.get("arguments", {})
            args_str = (
                json.dumps(args, ensure_ascii=False, sort_keys=True)
                if isinstance(args, (dict, list))
                else ""
                if args is None
                else str(args)
            )
            tc_obj: JsonObject = {
                "id": str(tc.get("id") or tc.get("tool_call_id") or f"call_{idx}"),
                "type": str(tc.get("type", "function")),
                "function": {"name": name, "arguments": args_str},
            }
            normalized_tcs.append(tc_obj)
        if normalized_tcs:
            cleaned["tool_calls"] = normalized_tcs

    if cleaned["role"] == "tool" and isinstance(msg.get("tool_call_id"), str):
        cleaned["tool_call_id"] = msg["tool_call_id"]

    return cleaned


def _split_and_clean_messages(
    raw_messages: Sequence[Mapping[str, Any]],
    *,
    strip_thinking: bool,
    ensure_thinking: bool,
    split_compaction: bool,
) -> list[list[JsonObject]]:
    from areal.dataset.swe_sft.messages import _clean_message

    segments: list[list[JsonObject]] = [[]]
    for msg in raw_messages:
        if not isinstance(msg, Mapping):
            raise ValueError("Each message must be a JSON object")
        if _message_is_compaction(msg):
            if split_compaction and segments[-1]:
                segments.append([])
            summary = msg.get("content") or msg.get("summary")
            if isinstance(summary, str) and summary.strip():
                segments[-1].append({"role": "user", "content": summary})
            continue
        if "role" not in msg or not isinstance(msg["role"], str) or not msg["role"]:
            raise ValueError("Each message must have a nonempty string 'role'")
        pre = _strip_encrypted_message_fields(msg, strip_thinking=strip_thinking)
        segments[-1].append(
            _clean_message(
                pre,
                strip_thinking=strip_thinking,
                ensure_thinking=ensure_thinking,
            )
        )
    return [seg for seg in segments if seg]


def _extract_segments(
    record: DataRecord,
    *,
    messages_field: str,
    steps_field: str | None,
    strip_thinking: bool,
    ensure_thinking: bool,
    split_compaction: bool,
) -> list[list[JsonObject]]:
    from areal.dataset.swe_sft.messages import _clean_message

    if steps_field is not None:
        raw_steps = record.data.get(steps_field)
        if not isinstance(raw_steps, list):
            raise ValueError(
                f"Missing list field {steps_field!r} in record {record.task_id!r}"
            )
        projected_segments = atif_steps_to_messages(
            raw_steps,
            strip_thinking=strip_thinking,
            split_compaction=split_compaction,
        )
        return [
            [
                _clean_message(
                    msg,
                    strip_thinking=strip_thinking,
                    ensure_thinking=ensure_thinking,
                )
                for msg in seg
            ]
            for seg in projected_segments
        ]

    raw_messages = record.data.get(messages_field)
    if not isinstance(raw_messages, list):
        raise ValueError(
            f"Missing list field {messages_field!r} in record {record.task_id!r}"
        )
    return _split_and_clean_messages(
        raw_messages,
        strip_thinking=strip_thinking,
        ensure_thinking=ensure_thinking,
        split_compaction=split_compaction,
    )


def _fallback_assistant_spans(
    messages: list[JsonObject],
    tokenizer: Any,
    kwargs: dict[str, Any],
    *,
    full_text: str,
    strip_thinking: bool,
    ensure_thinking: bool,
) -> list[tuple[int, int]]:
    """Locate exact character spans for each assistant turn without Jinja generation tags."""
    assistant_positions = [
        idx for idx, msg in enumerate(messages) if msg.get("role") == "assistant"
    ]
    n_asst = len(assistant_positions)
    if n_asst == 0:
        return []

    # Path A: Prefix-monotonic templates (Llama, Gemma, simple ChatML).
    # Verified strictly by exact prefix match against full_text.
    prefix_spans: list[tuple[int, int]] = []
    monotonic = True
    for pos in assistant_positions:
        try:
            before = tokenizer.apply_chat_template(
                messages[:pos],
                **kwargs,
                tokenize=False,
                add_generation_prompt=True,
            )
            after = tokenizer.apply_chat_template(
                messages[: pos + 1],
                **kwargs,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            monotonic = False
            break
        if (
            not isinstance(before, str)
            or not isinstance(after, str)
            or not full_text.startswith(before)
            or not full_text.startswith(after)
            or len(after) <= len(before)
        ):
            monotonic = False
            break
        start, end = len(before), len(after)
        if (
            strip_thinking
            and not ensure_thinking
            and full_text[start:end].startswith(_EMPTY_THINK_PREFIX)
        ):
            start += len(_EMPTY_THINK_PREFIX)
        prefix_spans.append((start, end))
    if monotonic and len(prefix_spans) == n_asst:
        return prefix_spans

    # Path B: ChatML templates with last_query_index (e.g. unpatched Qwen3.5 variants).
    template = getattr(tokenizer, "chat_template", None) or ""
    if "<|im_start|>" in template and "<|im_end|>" in template:
        matches = list(_CHATML_ASSISTANT_RE.finditer(full_text))
        if len(matches) != n_asst:
            raise BusinessFailure(
                f"ChatML assistant span mismatch: {n_asst} assistant messages "
                f"but {len(matches)} rendered assistant blocks"
            )
        spans: list[tuple[int, int]] = []
        for match in matches:
            start, end = match.start(1), match.end(1)
            if (
                strip_thinking
                and not ensure_thinking
                and full_text[start:end].startswith(_EMPTY_THINK_PREFIX)
            ):
                start += len(_EMPTY_THINK_PREFIX)
            spans.append((start, end))
        return spans

    raise ValueError(
        "Chat template lacks Jinja {% generation %} tracking and is not "
        "prefix-monotonic; add generation tracking to tokenizer.chat_template"
    )


def _fallback_tokenize_and_mask(
    messages: list[JsonObject],
    tokenizer: Any,
    tools: list[JsonObject] | None,
    *,
    error_indices: list[int],
    parse_tool_call_args: bool,
    strip_thinking: bool,
    ensure_thinking: bool,
) -> tuple[list[int], list[int]]:
    from areal.dataset.swe_sft.tokenization import _parse_tool_call_arguments

    kwargs: dict[str, Any] = {}
    if tools is not None:
        kwargs["tools"] = tools
    rendered_messages = (
        _parse_tool_call_arguments(messages) if parse_tool_call_args else messages
    )
    full_text = tokenizer.apply_chat_template(
        rendered_messages,
        **kwargs,
        tokenize=False,
        add_generation_prompt=False,
    )
    spans = _fallback_assistant_spans(
        rendered_messages,
        tokenizer,
        kwargs,
        full_text=full_text,
        strip_thinking=strip_thinking,
        ensure_thinking=ensure_thinking,
    )
    encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    input_ids = [int(tok) for tok in encoded["input_ids"]]
    offsets = encoded["offset_mapping"]
    if len(offsets) != len(input_ids):
        raise ValueError("Tokenizer offset_mapping length differs from input_ids")

    skip = set(error_indices)
    selected_spans = [
        span for idx, span in enumerate(spans) if idx not in skip and span[1] > span[0]
    ]
    loss_mask = [0] * len(input_ids)
    for tok_idx, (cs, ce) in enumerate(offsets):
        if ce <= cs:
            continue
        if any(cs < end and ce > start for start, end in selected_spans):
            loss_mask[tok_idx] = 1
    return input_ids, loss_mask


def _pack_segment(
    *,
    tokenizer_path: str,
    messages: list[JsonObject],
    tools: list[JsonObject] | None,
    supervised_turns: list[int] | None,
    strip_thinking: bool,
    ensure_thinking: bool,
    parse_tool_call_args: bool | None,
) -> JsonObject:
    """Worker entrypoint (thread- and spawn-process-safe) for tokenizing one segment."""
    from areal.dataset.swe_sft.tokenization import _tokenize_and_mask

    tokenizer, has_native_tracking = _load_tokenizer(tokenizer_path)
    template = getattr(tokenizer, "chat_template", None) or ""
    effective_parse_args = (
        ("tool_call.arguments|items" in template)
        if parse_tool_call_args is None
        else parse_tool_call_args
    )

    n_asst = sum(1 for msg in messages if msg.get("role") == "assistant")
    if n_asst == 0:
        return {"skip": True, "reason": "no_assistant_turns"}

    if supervised_turns is not None:
        supervised_set = set(supervised_turns)
        if not supervised_set:
            return {"skip": True, "reason": "no_supervised_turns"}
        error_indices = [idx for idx in range(n_asst) if idx not in supervised_set]
    else:
        error_indices = []

    if has_native_tracking:
        packed = _tokenize_and_mask(
            messages,
            tokenizer,
            tools,
            split_mode="trajectory",
            error_indices=error_indices,
            parse_tool_call_args=effective_parse_args,
        )
        if packed is None:
            raise BusinessFailure("Native assistant-mask generation failed")
        input_ids, loss_mask = packed
        input_ids = [int(tok) for tok in input_ids]
        loss_mask = [int(m) for m in loss_mask]
    else:
        input_ids, loss_mask = _fallback_tokenize_and_mask(
            messages,
            tokenizer,
            tools,
            error_indices=error_indices,
            parse_tool_call_args=effective_parse_args,
            strip_thinking=strip_thinking,
            ensure_thinking=ensure_thinking,
        )

    if not input_ids or not any(loss_mask):
        return {"skip": True, "reason": "zero_supervised_tokens"}

    return {
        "skip": False,
        "input_ids": input_ids,
        "loss_mask": loss_mask,
    }


def _resolve_tokenizer_path(tokenizer_path: str, base_dir: Path) -> str:
    candidate = Path(tokenizer_path)
    if candidate.is_absolute():
        return str(candidate.resolve()) if candidate.exists() else tokenizer_path
    rel = base_dir / candidate
    if rel.exists():
        return str(rel.resolve())
    return tokenizer_path


@dataclass
class PackSFTOperator(DataOperator):
    """Convert clean chat messages or ATIF steps into pretokenized SFT input_ids/loss_mask."""

    tokenizer_path: str
    messages_field: str = "messages"
    steps_field: str | None = None
    tools_field: str | None = "tools"
    supervised_turns_field: str | None = None
    strip_thinking: bool = True
    ensure_thinking: bool = False
    split_compaction: bool = True
    parse_tool_call_args: bool | None = None
    max_length: int | None = None
    on_too_long: Literal["drop", "error"] = "drop"
    replace_data: bool = True
    batch_size: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.tokenizer_path, str) or not self.tokenizer_path.strip():
            raise ValueError("pack_sft.tokenizer_path must be a nonempty string")
        if not isinstance(self.messages_field, str) or not self.messages_field.strip():
            raise ValueError("pack_sft.messages_field must be a nonempty string")
        for attr in ("steps_field", "tools_field", "supervised_turns_field"):
            val = getattr(self, attr)
            if val is not None and (not isinstance(val, str) or not val.strip()):
                raise ValueError(f"pack_sft.{attr} must be a nonempty string")
        for attr in (
            "strip_thinking",
            "ensure_thinking",
            "split_compaction",
            "replace_data",
        ):
            if not isinstance(getattr(self, attr), bool):
                raise ValueError(f"pack_sft.{attr} must be a boolean")
        if self.parse_tool_call_args is not None and not isinstance(
            self.parse_tool_call_args, bool
        ):
            raise ValueError("pack_sft.parse_tool_call_args must be a boolean or None")
        if self.max_length is not None:
            positive_int(self.max_length, "max_length")
        if self.on_too_long not in {"drop", "error"}:
            raise ValueError("pack_sft.on_too_long must be 'drop' or 'error'")
        positive_int(self.batch_size, "batch_size")

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        from areal.dataset.swe_sft.pipeline import _tokenizer_identity

        resolved_path = _resolve_tokenizer_path(self.tokenizer_path, ctx.base_dir)
        tokenizer, has_native_tracking = _load_tokenizer(resolved_path)
        tok_identity = _tokenizer_identity(tokenizer)
        tok_digest = identity(tok_identity)
        namespace = "pack_sft:" + identity(
            {
                "version": 1,
                "tokenizer": tok_identity,
                "native_tracking": has_native_tracking,
                "strip_thinking": self.strip_thinking,
                "ensure_thinking": self.ensure_thinking,
                "parse_tool_call_args": self.parse_tool_call_args,
            }
        )
        result = OperatorResult(
            provenance={
                "tokenizer_path": self.tokenizer_path,
                "tokenizer_digest": tok_digest,
                "native_generation_tracking": has_native_tracking,
            }
        )

        def _prepare_work_items(
            batch: list[DataRecord],
        ) -> list[tuple[DataRecord, str, JsonObject]]:
            items: list[tuple[DataRecord, str, JsonObject]] = []
            for record in batch:
                result.stats.before += 1
                segments = _extract_segments(
                    record,
                    messages_field=self.messages_field,
                    steps_field=self.steps_field,
                    strip_thinking=self.strip_thinking,
                    ensure_thinking=self.ensure_thinking,
                    split_compaction=self.split_compaction,
                )
                if not segments:
                    result.stats.excluded += 1
                    continue

                tools: list[JsonObject] | None = None
                if self.tools_field is not None:
                    raw_tools = record.data.get(self.tools_field)
                    if raw_tools is not None:
                        if not isinstance(raw_tools, list):
                            raise ValueError(
                                f"Field {self.tools_field!r} must be a list of tool "
                                f"definitions in record {record.task_id!r}"
                            )
                        tools = raw_tools

                total_asst = sum(
                    sum(1 for m in seg if m.get("role") == "assistant")
                    for seg in segments
                )
                global_supervised: set[int] | None = None
                if self.supervised_turns_field is not None:
                    raw_turns = _lookup_dotted_field(
                        record.data,
                        self.supervised_turns_field,
                        label="pack_sft.supervised_turns_field",
                    )
                    if not isinstance(raw_turns, list) or any(
                        type(idx) is not int or idx < 0 or idx >= total_asst
                        for idx in raw_turns
                    ):
                        raise ValueError(
                            f"Field {self.supervised_turns_field!r} in record "
                            f"{record.task_id!r} must be a list of assistant turn "
                            f"indices in [0, {total_asst})"
                        )
                    global_supervised = set(raw_turns)

                asst_offset = 0
                multi_seg = len(segments) > 1
                for seg_idx, seg_msgs in enumerate(segments):
                    seg_asst = sum(1 for m in seg_msgs if m.get("role") == "assistant")
                    seg_turns: list[int] | None = None
                    if global_supervised is not None:
                        seg_turns = [
                            local_idx
                            for local_idx in range(seg_asst)
                            if (asst_offset + local_idx) in global_supervised
                        ]
                    asst_offset += seg_asst
                    seg_task_id = (
                        f"{record.task_id}#seg{seg_idx}"
                        if multi_seg
                        else record.task_id
                    )
                    req: JsonObject = {
                        "tokenizer_path": resolved_path,
                        "messages": seg_msgs,
                        "tools": tools,
                        "supervised_turns": seg_turns,
                        "strip_thinking": self.strip_thinking,
                        "ensure_thinking": self.ensure_thinking,
                        "parse_tool_call_args": self.parse_tool_call_args,
                    }
                    items.append((record, seg_task_id, req))
            return items

        def generate() -> Iterator[DataRecord]:
            seen_ids: set[str] = set()
            for batch in batches(inputs, self.batch_size):
                work_items = _prepare_work_items(batch)
                if not work_items:
                    continue
                outcomes = ctx.executor.execute(
                    _pack_segment,
                    (req for _, _, req in work_items),
                    namespace=namespace,
                )
                for (record, seg_task_id, _), outcome in zip(
                    work_items, outcomes, strict=True
                ):
                    outcome.count(result.stats)
                    if outcome.status == "infra":
                        raise TransientInfraError(outcome.error)
                    if outcome.status == "business":
                        result.stats.excluded += 1
                        continue
                    payload = outcome.value
                    if not isinstance(payload, dict) or payload.get("skip"):
                        result.stats.excluded += 1
                        continue
                    input_ids = payload["input_ids"]
                    loss_mask = payload["loss_mask"]
                    if self.max_length is not None and len(input_ids) > self.max_length:
                        if self.on_too_long == "error":
                            raise ValueError(
                                f"Packed SFT sample {seg_task_id!r} exceeds max_length "
                                f"({len(input_ids)} > {self.max_length})"
                            )
                        result.stats.excluded += 1
                        continue
                    if seg_task_id in seen_ids:
                        raise ValueError(
                            f"Duplicate task_id {seg_task_id!r} produced by pack_sft"
                        )
                    seen_ids.add(seg_task_id)
                    packed_fields: JsonObject = {
                        "input_ids": input_ids,
                        "loss_mask": loss_mask,
                    }
                    new_data = (
                        packed_fields
                        if self.replace_data
                        else (record.data | packed_fields)
                    )
                    result.stats.after += 1
                    yield DataRecord(
                        seg_task_id,
                        new_data,
                        {} if self.replace_data else dict(record.files),
                    )

        result.records = generate()
        return result
