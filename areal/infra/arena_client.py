# SPDX-License-Identifier: Apache-2.0
"""Client helpers for the Arena online Stream OpenAPI."""

from __future__ import annotations

import asyncio
import math
import os
import ssl
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from numbers import Real
from typing import Any, Literal
from urllib.parse import parse_qs, quote, urlsplit

import httpx

from areal.infra.rollout_clock import current_launch_clock
from areal.utils import logging

logger = logging.getLogger("ArenaOpenAPIClient")

LLMProtocol = Literal["anthropic", "responses", "chat_completions"]


class ArenaAPIError(RuntimeError):
    """Raised when the Arena OpenAPI returns an invalid or failed response."""


class ArenaNotFound(ArenaAPIError):
    """The operation exhausted its 404 budget; its origin still needs diagnosis."""

    def route_probe(self) -> str:
        cause = self.__cause__
        if not isinstance(cause, httpx.HTTPStatusError):
            return ""
        raw_path = cause.request.url.raw_path.decode("ascii").split("?", 1)[0]
        _, separator, relative = raw_path.partition("/openapi/v1/")
        path = separator + relative
        if not path.startswith("/openapi/v1/") or not path.endswith(
            ("/launch_one_task", "/result")
        ):
            return ""
        # A typed application error identifies a resource. A bare gateway 404
        # cannot establish that either the Stream item or the Task is missing.
        try:
            body = cause.response.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            detail = " ".join(
                str(body.get(key, ""))
                for key in ("error", "error_code", "code", "message")
            ).lower()
            if any(
                resource in detail
                for resource in (
                    "task",
                    "stream",
                    "data_id",
                    "model",
                    "harness",
                    "reward",
                    "dataset",
                )
            ):
                return ""
        return path


class ArenaConfigurationError(ArenaAPIError):
    """Incompatible configured stream or reward reference."""


@dataclass(frozen=True)
class ArenaTaskResult:
    """Stable Arena task-result envelope.

    ``raw`` is deliberately opaque. Its schema is owned by the configured Arena
    reward implementation and may also be ``None`` for successful tasks.
    """

    task_id: str
    status: str
    score: float | None
    raw: Any = None
    artifacts_uri: str | None = None
    trace_id: str | None = None
    computed_at: str | None = None
    # Optional telemetry is validated separately from the authoritative score.
    sub_scores: Any = None
    rollout_clock: dict[str, dict[str, int | str]] | None = None


def _arena_task_type_from_tags(tags: Any) -> str:
    """Extract a task type from tags, falling back when metadata is unusable."""
    if tags is None:
        return "unknown"
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        return "unknown"

    task_types = {
        tag.removeprefix("domain:").strip()
        for tag in tags
        if tag.startswith("domain:") and tag.removeprefix("domain:").strip()
    }
    if len(task_types) > 1:
        return "unknown"
    return next(iter(task_types), "unknown")


class ArenaTaskFailedError(ArenaAPIError):
    """Raised when an Arena task reaches a failed terminal status."""

    def __init__(
        self,
        task_id: str,
        status: str,
        payload: Mapping[str, Any] | None = None,
        result: ArenaTaskResult | None = None,
    ) -> None:
        self.task_id = task_id
        self.status = status
        self.payload = dict(payload or {})
        self.result = result
        self.harness_result: dict[str, Any] | None = None
        self.whitebox_lifecycle: dict[str, Any] | None = None
        super().__init__(f"Arena task {task_id!r} failed with {status}")


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or status_code >= 500


def _is_retryable_response(
    response: httpx.Response, method: str, *, retry_gateway_timeout: bool = False
) -> bool:
    if _is_retryable_status(response.status_code):
        return True
    if response.status_code == 302:
        location = response.headers.get("location", "")
        marker = parse_qs(urlsplit(location).query).get("fromspanner")
        # A gateway timeout may occur after a task launch was accepted.
        return marker == ["apigwmoe_502"] or (
            marker == ["arenaonlinegateway_504"]
            and (method in ("GET", "DELETE") or retry_gateway_timeout)
        )
    if response.status_code != 403:
        return False
    return "spanner-http-ant-group-watch-all" in response.text[:1000]


def _is_retryable_result_response(response: httpx.Response) -> bool:
    """Only known transient failures may outlive the bounded request retries."""
    if response.status_code >= 500:
        return response.status_code in {500, 502, 503, 504}
    return _is_retryable_response(response, "GET")


def resolve_arena_credentials(
    base_url: str = "",
    api_token: str = "",
) -> tuple[str, str]:
    """Resolve Arena connection settings without embedding credentials in configs."""
    resolved_base_url = base_url or os.getenv("ARENA_OPENAPI_BASE", "")
    resolved_api_token = api_token or os.getenv("ARENA_OPENAPI_TOKEN", "")
    if not resolved_base_url:
        raise ValueError(
            "Arena OpenAPI base URL is required; set econfig.arena_base_url or "
            "ARENA_OPENAPI_BASE"
        )
    if not resolved_api_token:
        raise ValueError("ARENA_OPENAPI_TOKEN is required")
    return resolved_base_url.rstrip("/"), resolved_api_token


def _response_json(response: httpx.Response) -> Any:
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        body = response.text[:500]
        error = ArenaNotFound if response.status_code == 404 else ArenaAPIError
        raise error(
            f"Arena OpenAPI returned HTTP {response.status_code}: {body}"
        ) from exc
    try:
        return response.json()
    except ValueError as exc:
        raise ArenaAPIError("Arena OpenAPI returned a non-JSON response") from exc


def _stream_from_payload(payload: Any) -> dict[str, Any]:
    """Extract one Stream from direct-get response envelope variants."""

    if not isinstance(payload, Mapping):
        raise ArenaAPIError("Arena Stream response must be a JSON object")
    data = payload.get("data", payload)
    if not isinstance(data, Mapping):
        raise ArenaAPIError("Arena Stream response is missing the Stream object")
    stream = data.get("stream", data)
    if not isinstance(stream, Mapping):
        raise ArenaAPIError("Arena Stream response is missing the Stream object")
    return dict(stream)


def _optional_string(payload: Mapping[str, Any], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ArenaAPIError(f"Arena task result field {key!r} must be a string")
    return value


def _parse_task_result(
    payload: Any,
    *,
    fallback_task_id: str = "",
) -> ArenaTaskResult:
    """Parse only the stable top-level result envelope.

    In particular, no recursive reward discovery is performed: heterogeneous
    grader data under ``raw`` must never become an RL reward accidentally.
    """

    # Preserve the legacy launch API's explicit control-plane envelope support
    # without recursively searching opaque grader-owned ``raw`` data.
    result_payload = payload
    control_fields = {
        "task_id",
        "status",
        "score",
        "raw",
        "artifacts_uri",
        "trace_id",
        "computed_at",
    }
    for _ in range(4):
        if isinstance(result_payload, Real) and not isinstance(result_payload, bool):
            score = float(result_payload)
            if not math.isfinite(score):
                raise ArenaAPIError("Arena task result 'score' must be finite")
            return ArenaTaskResult(
                task_id=fallback_task_id or "launch_one_task",
                status="DONE",
                score=score,
            )
        if not isinstance(result_payload, Mapping):
            raise ArenaAPIError("Arena task result must be a JSON object or number")
        if control_fields.intersection(result_payload):
            break
        nested = next(
            (
                result_payload[key]
                for key in ("result", "output", "task", "data")
                if key in result_payload
            ),
            None,
        )
        if nested is None:
            break
        result_payload = nested
    if not isinstance(result_payload, Mapping):
        raise ArenaAPIError("Arena task result must be a JSON object or number")

    task_id = result_payload.get("task_id", fallback_task_id)
    if not isinstance(task_id, str) or not task_id:
        raise ArenaAPIError("Arena task result is missing a valid 'task_id'")

    status_value = result_payload.get("status")
    if status_value is None and "score" in result_payload:
        status = "DONE"
    elif status_value is None and isinstance(result_payload.get("task_id"), str):
        status = "PENDING"
    elif isinstance(status_value, str) and status_value.strip():
        status = status_value.strip().upper()
    else:
        raise ArenaAPIError("Arena task result is missing a valid 'status'")

    score_value = result_payload.get("score")
    if score_value is None:
        score = None
    elif isinstance(score_value, Real) and not isinstance(score_value, bool):
        score = float(score_value)
        if not math.isfinite(score):
            raise ArenaAPIError("Arena task result 'score' must be finite")
    else:
        raise ArenaAPIError("Arena task result 'score' must be numeric or null")

    return ArenaTaskResult(
        task_id=task_id,
        status=status,
        score=score,
        raw=result_payload.get("raw"),
        artifacts_uri=_optional_string(result_payload, "artifacts_uri"),
        trace_id=_optional_string(result_payload, "trace_id"),
        computed_at=_optional_string(result_payload, "computed_at"),
        sub_scores=result_payload.get("sub_scores"),
        rollout_clock=result_payload.get("rollout_clock"),
    )


def infer_llm_protocol_from_harness(harness_key: str) -> LLMProtocol:
    """Infer the Harness client protocol from a Harness key or reference."""

    harness_key = harness_key.lower()
    if "claude" in harness_key:
        return "anthropic"
    if "codex" in harness_key:
        return "responses"
    return "chat_completions"


def infer_llm_protocol(stream: Mapping[str, Any]) -> LLMProtocol:
    """Select the client protocol used by a Stream's default Harness."""
    harness_ref = stream.get("default_harness_ref")
    harness_key = ""
    if isinstance(harness_ref, Mapping):
        key = harness_ref.get("key")
        if isinstance(key, str):
            harness_key = key
    return infer_llm_protocol_from_harness(harness_key)


def resolve_llm_protocol(
    stream: Mapping[str, Any],
    override: str = "",
) -> LLMProtocol:
    """Return an explicit protocol override or infer one from the Harness."""
    if not override:
        return infer_llm_protocol(stream)
    if override not in ("anthropic", "responses", "chat_completions"):
        raise ValueError(f"Unsupported Arena LLM protocol override: {override!r}")
    return override


def _llm_registration_payload(
    model_name: str,
    upstream_base_url: str,
    upstream_api_key: str,
    deployment_id: str,
    protocol: LLMProtocol,
) -> dict[str, Any]:
    if protocol not in ("anthropic", "responses", "chat_completions"):
        raise ValueError(f"Unsupported Arena LLM protocol: {protocol!r}")

    # ``protocol`` describes the Arena Harness client. The AReaL rollout
    # proxy itself exposes an OpenAI-compatible Chat Completions endpoint, so
    # advertise only that native upstream capability. Arena converts Messages
    # or Responses requests to Chat before forwarding them to this endpoint.
    return {
        "model_name": model_name,
        "endpoints": [
            {
                "endpoint_id": deployment_id,
                "upstream_model": model_name,
                "base_url": upstream_base_url.rstrip("/"),
                "api_key": upstream_api_key,
                "inbound_protos": ["chat"],
                "enabled": True,
            }
        ],
        "enabled": True,
        "metadata": {"deployment_id": deployment_id},
    }


async def _run_cleanup(operation: Coroutine[Any, Any, None]) -> None:
    """Finish one bounded cleanup before letting its caller release the HTTP client."""
    cleanup = asyncio.create_task(operation)
    interrupted = None
    while not cleanup.done():
        try:
            # Cancellation of the waiter leaves the cleanup and its deadline intact.
            await asyncio.wait({cleanup})
        except asyncio.CancelledError as exc:
            interrupted = exc
    if interrupted is not None:
        raise interrupted from (None if cleanup.cancelled() else cleanup.exception())
    cleanup.result()


class ArenaOpenAPIClient:
    """Small sync/async client for Stream discovery, datasets, and task launch."""

    MAX_DATASET_LIMIT = 1000
    FAILED_TASK_STATUSES = {
        "CANCELLED",
        "COLLECT_FAILED",
        "EVAL_FAILED",
        # The result endpoint may expose a grader ERROR even for a DONE task.
        "ERROR",
        "FAILED",
        "HARNESS_FAILED",
        "NO_OUTPUT",
        "SETUP_FAILED",
        "TIMEOUT",
    }

    async def get_harness_result_async(
        self,
        task_id: str,
        *,
        client: httpx.AsyncClient,
        timeout: float,
    ) -> dict[str, Any]:
        """Fetch the terminal Harness receipt for one failed task."""

        try:
            return await self._get_failure_artifact_async(
                task_id, "harness_result.json", client=client, timeout=timeout
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
        # Some native Harnesses register the same receipt under this name.
        return await self._get_failure_artifact_async(
            task_id, "native-receipt.json", client=client, timeout=timeout
        )

    async def get_whitebox_lifecycle_async(
        self, task_id: str, *, client: httpx.AsyncClient, timeout: float
    ) -> dict[str, Any]:
        """Fetch the bridge supervisor receipt without inferring from exit codes."""
        return await self._get_failure_artifact_async(
            task_id, "whitebox-lifecycle.json", client=client, timeout=timeout
        )

    async def _get_failure_artifact_async(
        self,
        task_id: str,
        artifact: Literal[
            "harness_result.json", "native-receipt.json", "whitebox-lifecycle.json"
        ],
        *,
        client: httpx.AsyncClient,
        timeout: float,
    ) -> dict[str, Any]:
        encoded_task_id = quote(task_id, safe="")
        url = f"{self.base_url}/api/artifacts/{encoded_task_id}/{artifact}"
        response = await self._async_request(
            client, "GET", url, headers=self._headers, timeout=timeout
        )
        response.raise_for_status()
        if len(response.content) > 65536:
            raise ArenaAPIError("Harness result artifact exceeds 64 KiB")
        try:
            result = response.json()
        except ValueError as exc:
            raise ArenaAPIError("Harness result artifact is not JSON") from exc
        if not isinstance(result, dict):
            raise ArenaAPIError("Harness result artifact must be a JSON object")
        return result

    def __init__(
        self,
        base_url: str = "",
        api_token: str = "",
        llm_api_key: str = "",
        timeout: float = 60.0,
        poll_interval: float = 5.0,
        request_retries: int = 3,
        group_recovery_enabled: bool = False,
    ) -> None:
        self.group_recovery_enabled = group_recovery_enabled
        self.check_result_service: Callable[[], Awaitable[None]] | None = None
        self.last_readable_result: str | None = None
        self.on_result_read: Callable[[], Awaitable[None]] | None = None
        self.base_url, self.api_token = resolve_arena_credentials(
            base_url=base_url,
            api_token=api_token,
        )
        self.llm_api_key = llm_api_key or os.getenv("ARENA_LLM_API_KEY", "")
        self.llm_base_url = (
            os.getenv("ARENA_LLM_BASE_URL", "") or f"{self.base_url}/api"
        ).rstrip("/")
        try:
            target = urlsplit(self.llm_base_url)
            valid_target = (
                target.scheme in {"http", "https"}
                and bool(target.hostname)
                and target.username is None
                and target.password is None
                and not target.query
                and not target.fragment
                and not any(char.isspace() for char in self.llm_base_url)
            )
            # Accessing port validates its syntax and range.
            target.port
        except ValueError:
            valid_target = False
        if not valid_target:
            raise ValueError(
                "Arena LLM base URL must be an absolute HTTP(S) URL without "
                "credentials, query or fragment; check ARENA_LLM_BASE_URL"
            )
        self.timeout = timeout
        self.poll_interval = poll_interval
        self.request_retries = request_retries

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_token}"}

    @property
    def llm_gateway_api_key(self) -> str:
        """Return the Arena gateway key required by launched Harness tasks."""
        if not self.llm_api_key:
            raise ValueError("ARENA_LLM_API_KEY is required for LLM gateway traffic")
        return self.llm_api_key

    def list_streams(
        self,
        status: str | None = "ACTIVE",
        *,
        client: httpx.Client | None = None,
    ) -> list[dict[str, Any]]:
        """Return online Streams, optionally filtered by status."""
        params = {"status": status} if status else None
        response = self._sync_request(
            "GET",
            f"{self.base_url}/openapi/v1/streams",
            client=client,
            params=params,
            headers=self._headers,
        )
        payload = _response_json(response)
        items = payload.get("items") if isinstance(payload, Mapping) else None
        if not isinstance(items, list):
            raise ArenaAPIError("Stream list response is missing an 'items' array")
        return [dict(item) for item in items if isinstance(item, Mapping)]

    async def list_streams_async(
        self,
        status: str | None = "ACTIVE",
        *,
        client: httpx.AsyncClient,
        timeout: float,
    ) -> list[dict[str, Any]]:
        """Asynchronously return Streams, optionally filtered by status."""

        params = {"status": status} if status else None
        response = await self._async_request(
            client,
            "GET",
            f"{self.base_url}/openapi/v1/streams",
            params=params,
            headers=self._headers,
            timeout=timeout,
        )
        payload = _response_json(response)
        items = payload.get("items") if isinstance(payload, Mapping) else None
        if not isinstance(items, list):
            raise ArenaAPIError("Stream list response is missing an 'items' array")
        return [dict(item) for item in items if isinstance(item, Mapping)]

    def get_published_version(
        self,
        kind: Literal["envs", "rewards", "harnesses"],
        key: str,
        version: str,
        *,
        client: httpx.Client | None = None,
    ) -> dict[str, Any]:
        """Read an exact published Env, reward, or Harness version for startup pinning."""
        if kind not in {"envs", "rewards", "harnesses"}:
            raise ValueError(f"Unsupported Arena version kind: {kind!r}")
        response = self._sync_request(
            "GET",
            f"{self.base_url}/openapi/v1/{kind}/{quote(key, safe='')}/versions/"
            f"{quote(version, safe='')}",
            client=client,
            headers=self._headers,
        )
        payload = _response_json(response)
        if isinstance(payload, Mapping) and "data" in payload:
            payload = payload["data"]
        if not isinstance(payload, Mapping) or (
            payload.get("key"),
            payload.get("version"),
            payload.get("status"),
        ) != (key, version, "PUBLISHED"):
            raise ArenaAPIError(
                f"Arena {kind} {key}@{version} did not return the exact PUBLISHED version"
            )
        return dict(payload)

    def resolve_stream(
        self,
        stream_id: str = "",
        *,
        client: httpx.Client | None = None,
    ) -> dict[str, Any]:
        """Resolve a Stream and retain metadata needed by the rollout Harness."""
        if stream_id:
            encoded_stream_id = quote(stream_id, safe="")
            response = self._sync_request(
                "GET",
                f"{self.base_url}/openapi/v1/streams/{encoded_stream_id}",
                client=client,
                headers=self._headers,
            )
            stream = _stream_from_payload(_response_json(response))
            if stream.get("stream_id") != stream_id:
                raise ArenaAPIError(
                    f"Arena Stream get returned id {stream.get('stream_id')!r}, "
                    f"expected {stream_id!r}"
                )
            status = stream.get("status")
            if status is not None and status != "ACTIVE":
                raise ArenaAPIError(
                    f"Arena Stream {stream_id!r} is not ACTIVE; status={status!r}"
                )
            return stream

        streams = self.list_streams(client=client)
        if not streams:
            raise ArenaAPIError("Arena OpenAPI returned no active Streams")
        return streams[0]

    async def resolve_stream_async(
        self,
        stream_id: str = "",
        *,
        client: httpx.AsyncClient,
        timeout: float,
    ) -> dict[str, Any]:
        """Asynchronously resolve one active Stream."""
        if stream_id:
            encoded_stream_id = quote(stream_id, safe="")
            response = await self._async_request(
                client,
                "GET",
                f"{self.base_url}/openapi/v1/streams/{encoded_stream_id}",
                headers=self._headers,
                timeout=timeout,
            )
            stream = _stream_from_payload(_response_json(response))
            if stream.get("stream_id") != stream_id:
                raise ArenaAPIError(
                    f"Arena Stream get returned id {stream.get('stream_id')!r}, "
                    f"expected {stream_id!r}"
                )
            status = stream.get("status")
            if status is not None and status != "ACTIVE":
                raise ArenaAPIError(
                    f"Arena Stream {stream_id!r} is not ACTIVE; status={status!r}"
                )
            return stream

        streams = await self.list_streams_async(client=client, timeout=timeout)
        if not streams:
            raise ArenaAPIError("Arena OpenAPI returned no active Streams")
        return streams[0]

    def resolve_stream_id(
        self,
        stream_id: str = "",
        *,
        client: httpx.Client | None = None,
    ) -> str:
        """Use an explicit Stream id or fall back to the first active Stream."""
        stream = self.resolve_stream(stream_id, client=client)
        selected = stream.get("stream_id")
        if not isinstance(selected, str) or not selected:
            raise ArenaAPIError("The selected Stream is missing 'stream_id'")
        return selected

    def _select_dataset_page(
        self,
        stream_id: str,
        limit: int,
        offset: int = 0,
        *,
        client: httpx.Client | None = None,
    ) -> dict[str, Any]:
        encoded_stream_id = quote(stream_id, safe="")
        url = f"{self.base_url}/openapi/v1/streams/{encoded_stream_id}/dataset"
        kwargs = {
            "params": {"limit": limit, "offset": offset},
            "headers": self._headers,
        }
        response = self._sync_request("POST", url, client=client, **kwargs)
        payload = _response_json(response)
        if not isinstance(payload, Mapping):
            raise ArenaAPIError("Dataset response must be a JSON object")
        return dict(payload)

    def get_all_dataset_rows(
        self,
        stream_id: str,
        llm_protocol: LLMProtocol = "chat_completions",
        *,
        client: httpx.Client | None = None,
    ) -> list[dict[str, str]]:
        """Load one Stream's complete dataset with stable, validated pagination."""
        first_page = self._select_dataset_page(
            stream_id,
            limit=1,
            client=client,
        )
        total = first_page.get("total")
        if not isinstance(total, int) or isinstance(total, bool) or total < 0:
            raise ArenaAPIError("Dataset response has an invalid 'total'")
        if total == 0:
            raise ArenaAPIError(f"Stream {stream_id!r} contains no dataset rows")

        if total == 1:
            page_specs = iter([(0, 1, first_page)])
        else:
            page_specs = (
                (
                    offset,
                    min(self.MAX_DATASET_LIMIT, total - offset),
                    None,
                )
                for offset in range(0, total, self.MAX_DATASET_LIMIT)
            )

        data_ids: list[str] = []
        item_by_data_id: dict[str, Mapping[str, Any]] = {}
        for expected_offset, expected_limit, page in page_specs:
            if page is None:
                page = self._select_dataset_page(
                    stream_id,
                    limit=expected_limit,
                    offset=expected_offset,
                    client=client,
                )
            page_total = page.get("total")
            if page_total != total:
                raise ArenaAPIError(
                    f"Stream {stream_id!r} dataset total changed during pagination: "
                    f"expected {total}, got {page_total!r}"
                )
            page_offset = page.get("offset")
            if page_offset != expected_offset:
                raise ArenaAPIError(
                    f"Stream {stream_id!r} dataset pagination returned offset "
                    f"{page_offset!r}, expected {expected_offset}"
                )
            page_limit = page.get("limit")
            if page_limit != expected_limit:
                raise ArenaAPIError(
                    f"Stream {stream_id!r} dataset pagination returned limit "
                    f"{page_limit!r}, expected {expected_limit}"
                )
            page_data_ids = page.get("data_ids")
            if not isinstance(page_data_ids, list) or not all(
                isinstance(data_id, str) and data_id for data_id in page_data_ids
            ):
                raise ArenaAPIError("Dataset response has an invalid 'data_ids' array")
            page_count = page.get("count")
            if page_count != len(page_data_ids):
                raise ArenaAPIError(
                    f"Stream {stream_id!r} dataset pagination returned count "
                    f"{page_count!r}, expected {len(page_data_ids)}"
                )
            duplicate_ids = set(data_ids).intersection(page_data_ids)
            if duplicate_ids or len(set(page_data_ids)) != len(page_data_ids):
                raise ArenaAPIError(
                    f"Stream {stream_id!r} dataset pagination returned duplicate ids"
                )
            data_ids.extend(page_data_ids)

            items = page.get("items")
            if items is None:
                continue
            if not isinstance(items, list) or len(items) != len(page_data_ids):
                raise ArenaAPIError("Dataset response has an invalid 'items' array")
            page_item_ids: set[str] = set()
            for item in items:
                if not isinstance(item, Mapping):
                    raise ArenaAPIError(
                        "Dataset response contains an invalid dataset item"
                    )
                item_data_id = item.get("data_id")
                if not isinstance(item_data_id, str) or not item_data_id:
                    raise ArenaAPIError("Dataset item is missing a valid 'data_id'")
                if item_data_id in item_by_data_id or item_data_id in page_item_ids:
                    raise ArenaAPIError(
                        f"Stream {stream_id!r} dataset items contain duplicate ids"
                    )
                item_by_data_id[item_data_id] = item
                page_item_ids.add(item_data_id)
            if page_item_ids != set(page_data_ids):
                raise ArenaAPIError(
                    "Dataset items do not match the returned 'data_ids'"
                )

        if len(data_ids) != total:
            raise ArenaAPIError(
                f"Dataset response returned {len(data_ids)} rows, expected {total}"
            )

        rows: list[dict[str, str]] = []
        for data_id in data_ids:
            item = item_by_data_id.get(data_id)
            rows.append(
                {
                    "data_id": data_id,
                    "stream_id": stream_id,
                    "llm_protocol": llm_protocol,
                    "arena_task_type": _arena_task_type_from_tags(
                        item.get("tags") if item is not None else None
                    ),
                }
            )
        return rows

    def register_llm_proxy(
        self,
        model_name: str,
        upstream_base_url: str,
        upstream_api_key: str,
        *,
        deployment_id: str | None = None,
        protocol: LLMProtocol = "chat_completions",
        client: httpx.Client | None = None,
    ) -> tuple[str, str]:
        """Register an AReaL OpenAI proxy and return its URL and model alias."""
        if not model_name.startswith("stream-areal-"):
            raise ValueError("Arena model_name must start with 'stream-areal-'")
        if not upstream_base_url:
            raise ValueError("upstream_base_url is required")
        if not upstream_api_key:
            raise ValueError("upstream_api_key is required")

        resolved_deployment_id = deployment_id or str(uuid.uuid4())
        payload = _llm_registration_payload(
            model_name=model_name,
            upstream_base_url=upstream_base_url,
            upstream_api_key=upstream_api_key,
            deployment_id=resolved_deployment_id,
            protocol=protocol,
        )
        response = self._sync_request(
            "POST",
            f"{self.base_url}/openapi/v1/llm/models",
            client=client,
            headers=self._headers,
            json=payload,
        )
        registration = _response_json(response)
        registered_url, registered_model_id = self._registered_llm_target(
            registration,
            model_name,
        )
        return registered_url, registered_model_id

    def _registered_llm_target(
        self,
        registration: Any,
        model_name: str,
    ) -> tuple[str, str]:
        """Resolve the LLM gateway API base and model alias from registration."""
        if not isinstance(registration, Mapping):
            raise ArenaAPIError("LLM registration response must be a JSON object")
        registered_model_id = registration.get("model_name")
        if not isinstance(registered_model_id, str) or not registered_model_id:
            raise ArenaAPIError("LLM registration response is missing model_name")
        if registered_model_id != model_name:
            raise ArenaAPIError(
                "LLM registration response returned an unexpected model_name: "
                f"{registered_model_id!r}"
            )
        return self.llm_base_url, registered_model_id

    async def register_llm_proxy_async(
        self,
        model_name: str,
        upstream_base_url: str,
        upstream_api_key: str,
        deployment_id: str,
        *,
        protocol: LLMProtocol = "chat_completions",
        client: httpx.AsyncClient,
        timeout: float = 180.0,
    ) -> tuple[str, str]:
        """Asynchronously register one rollout proxy session."""
        if not model_name.startswith("stream-areal-"):
            raise ValueError("Arena model_name must start with 'stream-areal-'")
        if not upstream_base_url:
            raise ValueError("upstream_base_url is required")
        if not upstream_api_key:
            raise ValueError("upstream_api_key is required")
        payload = _llm_registration_payload(
            model_name=model_name,
            upstream_base_url=upstream_base_url,
            upstream_api_key=upstream_api_key,
            deployment_id=deployment_id,
            protocol=protocol,
        )
        response = await self._async_request(
            client,
            "POST",
            f"{self.base_url}/openapi/v1/llm/models",
            headers=self._headers,
            json=payload,
            timeout=timeout,
        )
        registration = _response_json(response)
        return self._registered_llm_target(registration, model_name)

    async def renew_llm_proxy_async(
        self,
        model_name: str,
        *,
        client: httpx.AsyncClient,
        timeout: float = 180.0,
    ) -> bool:
        """Refresh a live route's idle lease without changing its configuration.

        Arena's empty PATCH preserves the route and updates updated_at, which
        excludes it from dynamic-model GC. GET alone does not renew this lease.
        A missing route returns False so its owner can restore the same alias.
        """
        if not model_name.startswith("stream-areal-"):
            raise ValueError("Arena model_name must start with 'stream-areal-'")
        response = await self._async_request(
            client,
            "PATCH",
            f"{self.base_url}/openapi/v1/llm/models/{quote(model_name, safe='')}",
            headers=self._headers,
            json={},
            timeout=timeout,
        )
        if response.status_code == 404:
            return False
        payload = _response_json(response)
        model = payload.get("data", payload) if isinstance(payload, Mapping) else None
        if not isinstance(model, Mapping) or model.get("model_name") != model_name:
            raise ArenaAPIError("LLM lease renewal returned an unexpected model_name")
        return True

    async def llm_proxy_exists_async(
        self,
        model_name: str,
        *,
        client: httpx.AsyncClient,
        timeout: float = 180.0,
    ) -> bool:
        """Return whether one dynamic LLM route still exists in Arena."""
        if not model_name.startswith("stream-areal-"):
            raise ValueError("Arena model_name must start with 'stream-areal-'")
        response = await self._async_request(
            client,
            "GET",
            f"{self.base_url}/openapi/v1/llm/models/{quote(model_name, safe='')}",
            headers=self._headers,
            timeout=timeout,
        )
        if response.status_code == 404:
            if self.group_recovery_enabled:
                _response_json(response)
            return False
        payload = _response_json(response)
        if not isinstance(payload, Mapping):
            raise ArenaAPIError("LLM model response must be a JSON object")
        model = payload.get("data", payload)
        if not isinstance(model, Mapping):
            raise ArenaAPIError("LLM model response is missing the model object")
        returned_name = model.get("model_name")
        if returned_name != model_name:
            raise ArenaAPIError(
                "LLM model response returned an unexpected model_name: "
                f"{returned_name!r}"
            )
        return True

    def delete_llm_proxy(
        self,
        model_name: str,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        """Delete one registered LLM model; missing models are clean."""
        response = self._sync_request(
            "DELETE",
            f"{self.base_url}/openapi/v1/llm/models/{quote(model_name, safe='')}",
            client=client,
            headers=self._headers,
        )
        if response.status_code == 404:
            return
        if 200 <= response.status_code < 300:
            return
        _response_json(response)

    async def delete_llm_proxy_async(
        self,
        model_name: str,
        *,
        client: httpx.AsyncClient,
        timeout: float = 180.0,
    ) -> None:
        """Asynchronously delete one registered LLM model."""
        response = await self._async_request(
            client,
            "DELETE",
            f"{self.base_url}/openapi/v1/llm/models/{quote(model_name, safe='')}",
            headers=self._headers,
            timeout=timeout,
        )
        if response.status_code == 404:
            return
        if 200 <= response.status_code < 300:
            return
        _response_json(response)

    def _sync_request(
        self,
        method: str,
        url: str,
        *,
        client: httpx.Client | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        request_client = (
            client if client is not None else httpx.Client(timeout=self.timeout)
        )
        try:
            for attempt in range(self.request_retries + 1):
                try:
                    response = request_client.request(method, url, **kwargs)
                except httpx.RequestError as exc:
                    if attempt == self.request_retries:
                        raise ArenaAPIError(
                            "Arena OpenAPI request failed after "
                            f"{attempt + 1} attempts: {type(exc).__name__}"
                        ) from exc
                    time.sleep(min(2**attempt, 10))
                    continue
                if not _is_retryable_response(response, method):
                    return response
                if attempt == self.request_retries:
                    return response
                response.close()
                time.sleep(min(2**attempt, 10))
        finally:
            if client is None:
                request_client.close()
        raise AssertionError("unreachable")

    async def _post_launch(
        self,
        client: httpx.AsyncClient,
        url: str,
        on_launch_success: Callable[[str | None], None] | None,
        **kwargs: Any,
    ) -> httpx.Response:
        # Shield only the POST already in flight. Cancellation during retry backoff
        # must never start another launch merely to recover an ID.
        post = asyncio.create_task(client.request("POST", url, **kwargs))
        try:
            return await asyncio.shield(post)
        except asyncio.CancelledError:
            await _run_cleanup(
                self._recover_cancelled_launch(client, post, on_launch_success)
            )
            raise

    async def _recover_cancelled_launch(
        self,
        client: httpx.AsyncClient,
        post: asyncio.Task[httpx.Response],
        on_launch_success: Callable[[str | None], None] | None,
    ) -> None:
        try:
            response = await asyncio.wait_for(post, timeout=min(self.timeout, 10.0))
            payload = _response_json(response)
            result = _parse_task_result(payload)
            if result.status not in self.FAILED_TASK_STATUSES | {"DONE", "OK"}:
                try:
                    if on_launch_success is not None:
                        on_launch_success(result.task_id)
                finally:
                    await self._request_job_cancellation(
                        client, payload, result.task_id
                    )
        except Exception as exc:
            logger.warning(
                "Could not recover Arena launch receipt after cancellation (%s)",
                type(exc).__name__,
            )

    async def probe_stream(self, stream_id: str) -> bool:
        from areal.infra.workflow_context import get_httpx_client
        from areal.infra.workflow_executor import WorkflowContractError

        client = await get_httpx_client()
        if not stream_id:
            raise WorkflowContractError(
                "Arena recovery requires the configured stream ID"
            )
        url = f"{self.base_url}/openapi/v1/streams/{quote(stream_id, safe='')}"
        try:
            async with asyncio.timeout(5.0):
                response = await client.get(url, headers=self._headers, timeout=5.0)
        except TimeoutError:
            return False
        except (httpx.InvalidURL, httpx.UnsupportedProtocol) as exc:
            raise WorkflowContractError("Invalid Arena probe URL") from exc
        except httpx.TransportError as exc:
            cause = exc
            while cause is not None:
                if isinstance(cause, ssl.SSLCertVerificationError):
                    raise WorkflowContractError(
                        "Arena probe TLS verification failed"
                    ) from exc
                cause = cause.__cause__ or cause.__context__
            return False
        if response.status_code == 404:
            try:
                control = await client.get(
                    f"{self.base_url}/openapi/v1/streams",
                    params={"limit": 1},
                    headers=self._headers,
                    timeout=5.0,
                )
            except httpx.TransportError:
                return False
            if control.status_code == 404 or _is_retryable_response(control, "GET"):
                return False
            raise WorkflowContractError(
                f"Arena stream probe returned HTTP 404 (stream list HTTP {control.status_code}); check routing and credentials"
            )
        if response.status_code in (
            408,
            429,
            500,
            502,
            503,
            504,
        ) or _is_retryable_response(response, "GET"):
            return False
        if response.status_code != 200:
            raise WorkflowContractError(
                f"Arena stream probe returned HTTP {response.status_code}; check routing and credentials"
            )
        try:
            stream = _stream_from_payload(response.json())
        except (ValueError, ArenaAPIError) as exc:
            raise WorkflowContractError("Invalid Arena stream probe payload") from exc
        if (
            stream.get("stream_id") != stream_id
            or stream.get("status", "ACTIVE") != "ACTIVE"
        ):
            raise WorkflowContractError("Arena stream identity or status mismatch")
        return True

    async def probe_route(self, path: str) -> bool:
        """Check method registration without launching a second task or reading its result again."""
        from areal.infra.workflow_context import get_httpx_client
        from areal.infra.workflow_executor import WorkflowContractError

        expected = "POST" if path.endswith("/launch_one_task") else "GET"
        client = await get_httpx_client()
        try:
            response = await client.request(
                "OPTIONS", self.base_url + path, headers=self._headers, timeout=5
            )
        except httpx.TransportError:
            return False
        if response.status_code == 404 or _is_retryable_response(response, "OPTIONS"):
            return False
        allowed = response.headers.get("allow") or response.headers.get(
            "access-control-allow-methods", ""
        )
        if response.status_code in (200, 204, 405) and expected in {
            m.strip().upper() for m in allowed.split(",")
        }:
            return True
        raise WorkflowContractError(
            f"Cannot verify Arena {expected} route: OPTIONS HTTP {response.status_code} without its expected Allow; check gateway routing and probe permissions"
        )

    async def probe_known_result(self, task_id: str) -> bool:
        """Verify the failing result route using a previously readable terminal task."""
        from areal.infra.workflow_context import get_httpx_client
        from areal.infra.workflow_executor import WorkflowContractError

        client = await get_httpx_client()
        url = f"{self.base_url}/openapi/v1/tasks/{quote(task_id, safe='')}/result"
        try:
            response = await client.get(url, headers=self._headers, timeout=5.0)
        except httpx.TransportError:
            return False
        if response.status_code == 404 or _is_retryable_response(response, "GET"):
            return False
        if response.status_code != 200:
            raise WorkflowContractError(
                f"Arena result probe returned HTTP {response.status_code}"
            )
        try:
            result = _parse_task_result(response.json(), fallback_task_id="")
        except (ValueError, ArenaAPIError) as exc:
            raise WorkflowContractError("Invalid Arena result probe payload") from exc
        if result.task_id != task_id:
            raise WorkflowContractError("Arena result probe identity mismatch")
        return True

    async def _async_request(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        _retry_count: int | None = None,
        _retry_gateway_timeout: bool = False,
        *,
        _launch: bool = False,
        _on_launch_success: Callable[[str | None], None] | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        if self.group_recovery_enabled:
            for attempt in range(3):
                try:
                    if _launch:
                        response = await self._post_launch(
                            client, url, _on_launch_success, **kwargs
                        )
                    else:
                        response = await client.request(method, url, **kwargs)
                except httpx.RequestError as exc:
                    raise ArenaAPIError("Arena transport failure") from exc
                if response.status_code != 404 or attempt == 2:
                    if response.status_code in (
                        401,
                        403,
                    ) and not _is_retryable_response(response, method):
                        raise ArenaConfigurationError(
                            f"Arena {method} permission denied (HTTP {response.status_code})"
                        )
                    return response
                await response.aclose()
                await asyncio.sleep(0.25 * (attempt + 1))

        retries = self.request_retries if _retry_count is None else _retry_count
        for attempt in range(retries + 1):
            try:
                if _launch:
                    response = await self._post_launch(
                        client, url, _on_launch_success, **kwargs
                    )
                else:
                    response = await client.request(method, url, **kwargs)
            except httpx.RequestError as exc:
                if attempt == retries:
                    raise ArenaAPIError(
                        f"Arena OpenAPI request failed after {attempt + 1} attempts: "
                        f"{type(exc).__name__}"
                    ) from exc
                await asyncio.sleep(min(2**attempt, 10))
                continue
            if not _is_retryable_response(
                response, method, retry_gateway_timeout=_retry_gateway_timeout
            ):
                return response
            if attempt == retries:
                return response
            await response.aclose()
            await asyncio.sleep(min(2**attempt, 10))
        raise AssertionError("unreachable")

    async def launch_one_task(
        self,
        stream_id: str,
        data_id: str,
        model_name: str,
        proxy_base_url: str,
        proxy_api_key: str,
        *,
        session_id: str = "",
        harness: str = "",
        reward: str = "",
        task_envs: Mapping[str, str] | None = None,
        experiment: str = "",
        metadata: Mapping[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
        on_launch_success: Callable[[str | None], None] | None = None,
    ) -> float:
        """Launch one Arena task and return its terminal score.

        This compatibility wrapper retains the original scalar API. New callers
        that need ``raw`` and provenance metadata should use
        :meth:`launch_one_task_result`.
        """

        result = await self.launch_one_task_result(
            stream_id=stream_id,
            data_id=data_id,
            model_name=model_name,
            proxy_base_url=proxy_base_url,
            proxy_api_key=proxy_api_key,
            session_id=session_id,
            harness=harness,
            reward=reward,
            task_envs=task_envs,
            experiment=experiment,
            metadata=metadata,
            client=client,
            on_launch_success=on_launch_success,
        )
        if result.score is None:
            raise ArenaAPIError("Successful Arena task result is missing score")
        return result.score

    def _one_task_request(
        self,
        stream_id: str,
        data_id: str,
        model_name: str,
        proxy_base_url: str,
        proxy_api_key: str,
        *,
        session_id: str = "",
        harness: str = "",
        reward: str = "",
        task_envs: Mapping[str, str] | None = None,
        experiment: str = "",
        metadata: Mapping[str, str] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        encoded_stream_id = quote(stream_id, safe="")
        url = f"{self.base_url}/openapi/v1/streams/{encoded_stream_id}/launch_one_task"
        launch_metadata = dict(metadata or {})
        if not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in launch_metadata.items()
        ):
            raise ValueError("Arena task metadata keys and values must be strings")
        envs = dict(task_envs or {})
        if not all(
            isinstance(key, str) and key and isinstance(value, str)
            for key, value in envs.items()
        ):
            raise ValueError("Arena task environment variables must be strings")
        envs.update(
            {
                "MODEL_NAME": model_name,
                "BASE_URL": proxy_base_url,
                "API_KEY": proxy_api_key,
            }
        )
        request = {
            "data_id": data_id,
            "model_name": model_name,
            "base_url": proxy_base_url,
            "api_key": proxy_api_key,
            "envs": envs,
        }
        clock = current_launch_clock.get()
        if clock is not None:
            request["rollout_clock"] = clock.launch(self.base_url)
        if session_id:
            request["session_id"] = session_id
        if harness:
            request["harness"] = harness
        if reward:
            request["reward"] = reward
        if experiment:
            request["experiment"] = experiment
        if launch_metadata:
            request["metadata"] = launch_metadata
        return url, request

    async def launch_one_task_receipt(
        self,
        stream_id: str,
        data_id: str,
        model_name: str,
        proxy_base_url: str,
        proxy_api_key: str,
        *,
        session_id: str = "",
        harness: str = "",
        reward: str = "",
        task_envs: Mapping[str, str] | None = None,
        experiment: str = "",
        metadata: Mapping[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
        on_launch_success: Callable[[str | None], None] | None = None,
    ) -> dict[str, Any]:
        """Submit one task and transfer its accepted job/task IDs to the caller.

        Resolves the trusted inline-worker binding and validates the 202 receipt
        before returning. The caller owns subsequent polling and cancellation.
        """
        url, request = self._one_task_request(
            stream_id,
            data_id,
            model_name,
            proxy_base_url,
            proxy_api_key,
            session_id=session_id,
            harness=harness,
            reward=reward,
            task_envs=task_envs,
            experiment=experiment,
            metadata=metadata,
        )
        session = (
            nullcontext(client)
            if client is not None
            else httpx.AsyncClient(timeout=self.timeout)
        )
        async with session as http:
            status, payload = await self._post_one_task(
                http, url, request, on_launch_success=on_launch_success
            )
            if (
                status != 202
                or not isinstance(payload, dict)
                or not isinstance(payload.get("task_id"), str)
                or not payload["task_id"]
                or not isinstance(payload.get("job_id"), str)
                or not payload["job_id"]
            ):
                await self._cancel_known_launch(http, payload)
                raise ArenaAPIError("Arena launch requires a 202 job and task receipt")
            if on_launch_success is not None:
                try:
                    on_launch_success(payload["task_id"])
                except BaseException:
                    await _run_cleanup(
                        self._request_job_cancellation(
                            http, payload, payload["task_id"]
                        )
                    )
                    raise
            return payload

    async def launch_one_task_result(
        self,
        stream_id: str,
        data_id: str,
        model_name: str,
        proxy_base_url: str,
        proxy_api_key: str,
        *,
        session_id: str = "",
        harness: str = "",
        reward: str = "",
        task_envs: Mapping[str, str] | None = None,
        experiment: str = "",
        metadata: Mapping[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
        on_launch_success: Callable[[str | None], None] | None = None,
    ) -> ArenaTaskResult:
        """Launch a task with optional experiment and string-valued metadata."""
        url, request = self._one_task_request(
            stream_id,
            data_id,
            model_name,
            proxy_base_url,
            proxy_api_key,
            session_id=session_id,
            harness=harness,
            reward=reward,
            task_envs=task_envs,
            experiment=experiment,
            metadata=metadata,
        )
        if client is not None:
            return await self._launch_and_wait(
                client,
                url,
                request,
                on_launch_success=on_launch_success,
            )
        async with httpx.AsyncClient(timeout=self.timeout) as owned_client:
            return await self._launch_and_wait(
                owned_client,
                url,
                request,
                on_launch_success=on_launch_success,
            )

    async def _post_one_task(
        self,
        client: httpx.AsyncClient,
        url: str,
        request: dict[str, Any],
        *,
        on_launch_success: Callable[[str | None], None] | None = None,
    ) -> tuple[int, Any]:
        response = await self._async_request(
            client,
            "POST",
            url,
            _launch=True,
            _on_launch_success=on_launch_success,
            json=request,
            headers=self._headers,
            **({"follow_redirects": False} if "rollout_clock" in request else {}),
        )
        clock = current_launch_clock.get()
        if clock is not None and not response.is_success:
            from areal.infra.workflow_executor import WorkflowContractError

            # Error bodies from an incompatible gateway can echo launch credentials.
            message = f"Arena clock-bound launch returned HTTP {response.status_code}"
            if 400 <= response.status_code < 500 and response.status_code != 429:
                raise WorkflowContractError(message)
            raise ArenaAPIError(message)
        payload = _response_json(response)
        if clock is not None:
            try:
                clock.verify_launch(response.status_code, payload)
            except Exception:
                await self._cancel_known_launch(client, payload)
                raise
        return response.status_code, payload

    async def _launch_and_wait(
        self,
        client: httpx.AsyncClient,
        url: str,
        request: dict[str, Any],
        *,
        on_launch_success: Callable[[str | None], None] | None = None,
    ) -> ArenaTaskResult:
        _, payload = await self._post_one_task(
            client, url, request, on_launch_success=on_launch_success
        )
        result = _parse_task_result(payload, fallback_task_id="launch_one_task")
        status = result.status
        task_id = result.task_id
        has_task_id = task_id != "launch_one_task"
        if status in self.FAILED_TASK_STATUSES:
            raise ArenaTaskFailedError(
                result.task_id,
                status,
                payload if isinstance(payload, Mapping) else None,
                result,
            )
        if status and status not in {"DONE", "OK"}:
            if has_task_id:
                try:
                    if on_launch_success is not None:
                        on_launch_success(task_id)
                    return await self._poll_task_result(client, task_id)
                except ArenaTaskFailedError:
                    # The server has already finished this task. Preserve its
                    # failure receipt rather than cancelling a terminal job.
                    raise
                except (Exception, asyncio.CancelledError):
                    # Worker destruction cancels pending workflows before Ray
                    # stops the RPC processes. Finish remote cleanup while the
                    # workflow's HTTP client and proxy route are still alive.
                    await _run_cleanup(
                        self._request_job_cancellation(client, payload, task_id)
                    )
                    raise
            raise ArenaAPIError(
                f"launch_one_task response has status {status} but no task_id to poll"
            )

        if result.score is None:
            raise ArenaAPIError(
                "launch_one_task terminal response is missing top-level 'score'"
            )
        if on_launch_success is not None:
            on_launch_success(task_id if has_task_id else None)
        return result

    async def _cancel_known_launch(
        self, client: httpx.AsyncClient, payload: Any
    ) -> None:
        if not isinstance(payload, dict):
            return
        task_id = payload.get("task_id")
        job_id = payload.get("job_id")
        if isinstance(task_id, str) and task_id:
            await _run_cleanup(self._request_job_cancellation(client, payload, task_id))
        elif isinstance(job_id, str) and job_id:
            await _run_cleanup(self._request_job_cancellation(client, payload, ""))

    async def _request_job_cancellation(
        self,
        client: httpx.AsyncClient,
        launch_payload: Any,
        task_id: str,
    ) -> None:
        """Best-effort, bounded cleanup of this launch's single-task job.

        Never scan an experiment or cancel by shared model name: other workflows
        can still be using that model. A lost launch response or a force-killed
        worker cannot be recovered by this in-process cleanup.
        """
        from areal.utils import logging

        logger = logging.getLogger("ArenaStreamAgent")
        job_id = None
        try:
            async with asyncio.timeout(min(self.timeout, 10.0)):
                # These reads and cancellation of a known job are safe to retry
                # independently of task creation. Short gateway outages should
                # use the existing cleanup window, even when launch retries are
                # disabled. The outer deadline still bounds requests/backoffs.
                cleanup_retries = max(self.request_retries, 4)
                if isinstance(launch_payload, Mapping):
                    job_id = launch_payload.get("job_id")
                if not isinstance(job_id, str) or not job_id:
                    # Older launch envelopes only expose task_id. Resolve its
                    # actual job without inferring IDs from naming conventions.
                    encoded_task_id = quote(task_id, safe="")
                    response = await self._async_request(
                        client,
                        "GET",
                        f"{self.base_url}/openapi/v1/tasks/{encoded_task_id}",
                        _retry_count=cleanup_retries,
                        headers=self._headers,
                    )
                    task_payload = _response_json(response)
                    if isinstance(task_payload, Mapping):
                        task = task_payload.get("task", task_payload)
                        if isinstance(task, Mapping) and task.get("task_id") == task_id:
                            job_id = task.get("job_id")
                if not isinstance(job_id, str) or not job_id:
                    raise ArenaAPIError("Arena launch has no resolvable job_id")
                encoded_job_id = quote(job_id, safe="")
                response = await self._async_request(
                    client,
                    "POST",
                    f"{self.base_url}/openapi/v1/jobs/{encoded_job_id}/cancel",
                    _retry_count=cleanup_retries,
                    # Cancelling an exact known job is safe to replay. A launch
                    # POST must never opt in to this ambiguous gateway retry.
                    _retry_gateway_timeout=True,
                    headers=self._headers,
                )
                # A terminal job can race with cancellation. The cancel endpoint
                # rejects terminal jobs with 409 and missing jobs with 404.
                if response.status_code not in {404, 409}:
                    response.raise_for_status()
                logger.info(
                    "Arena job cleanup finished: job_id=%s task_id=%s http_status=%s",
                    job_id,
                    task_id,
                    response.status_code,
                )
        except (Exception, asyncio.CancelledError):
            # Cleanup must not replace the original timeout, cancellation or
            # transport error, nor prevent the remaining workers from exiting.
            logger.warning(
                "Arena job cleanup failed: job_id=%s task_id=%s",
                job_id or "unknown",
                task_id,
                exc_info=True,
            )

    async def _poll_task_result(
        self,
        client: httpx.AsyncClient,
        task_id: str,
    ) -> ArenaTaskResult:
        encoded_task_id = quote(task_id, safe="")
        url = f"{self.base_url}/openapi/v1/tasks/{encoded_task_id}/result"
        failed_reads = 0
        while True:
            try:
                response = await self._async_request(
                    client,
                    "GET",
                    url,
                    headers=self._headers,
                )
            except ArenaAPIError as exc:
                cause = exc.__cause__
                if not isinstance(
                    cause,
                    (
                        httpx.TimeoutException,
                        httpx.NetworkError,
                        httpx.RemoteProtocolError,
                    ),
                ):
                    raise
                if self.check_result_service:
                    await self.check_result_service()
                failed_reads += 1
                if failed_reads & (failed_reads - 1) == 0:
                    logger.warning(
                        "Transient result read failed for task %s (%s, %d failed reads); "
                        "continuing to poll the same task",
                        task_id,
                        type(cause).__name__,
                        failed_reads,
                    )
                # The Task already exists. Keep its route and siblings alive;
                # the caller's episode timeout/cancellation still bounds this wait.
                await asyncio.sleep(self.poll_interval)
                continue
            if _is_retryable_result_response(response):
                if self.check_result_service:
                    await self.check_result_service()
                failed_reads += 1
                if failed_reads & (failed_reads - 1) == 0:
                    logger.warning(
                        "Transient result response for task %s (HTTP %d, %d failed reads); "
                        "continuing to poll the same task",
                        task_id,
                        response.status_code,
                        failed_reads,
                    )
                await response.aclose()
                await asyncio.sleep(self.poll_interval)
                continue
            if failed_reads:
                logger.info(
                    "Result reads recovered for task %s after %d failed reads",
                    task_id,
                    failed_reads,
                )
                failed_reads = 0
            payload = _response_json(response)
            result = _parse_task_result(payload, fallback_task_id=task_id)
            if result.task_id != task_id:
                raise ArenaAPIError(
                    "Arena task result returned an unexpected task_id: "
                    f"{result.task_id!r}"
                )
            if self.on_result_read is not None:
                await self.on_result_read()
            if result.status in self.FAILED_TASK_STATUSES:
                raise ArenaTaskFailedError(
                    task_id,
                    result.status,
                    payload if isinstance(payload, Mapping) else None,
                    result,
                )
            if result.status in {"DONE", "OK"}:
                self.last_readable_result = task_id
                if result.score is None:
                    raise ArenaAPIError(
                        "Arena terminal task result is missing top-level 'score'"
                    )
                return result
            await asyncio.sleep(self.poll_interval)
