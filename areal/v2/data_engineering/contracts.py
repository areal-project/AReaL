# SPDX-License-Identifier: Apache-2.0
"""Core data records, execution counters, and RFC 8785 deterministic identities."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

JsonObject = dict[str, Any]


def positive_int(value: int, name: str, *, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _encode(value: Any) -> str:
    # JCS sections 3.2.2-3.2.3. Python's shortest round-trip digits need
    # ECMAScript's decimal cutoffs, exponent spelling and negative-zero rule.
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JCS requires finite numbers")
        if value == 0:
            return "0"
        digits = repr(value)
        if 1e-6 <= abs(value) < 1e21:
            return format(Decimal(digits), "f").removesuffix(".0")
        mantissa, exponent = digits.split("e")
        return f"{mantissa}e{int(exponent):+d}"
    if isinstance(value, int) and abs(value) > 2**53 - 1:
        raise ValueError("Encode integers outside the I-JSON safe range as strings")
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("JCS object keys must be strings")
        keys = sorted(value, key=lambda k: k.encode("utf-16be"))
        return "{" + ",".join(_encode(k) + ":" + _encode(value[k]) for k in keys) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(map(_encode, value)) + "]"
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def canonical_json_bytes(value: Any) -> bytes:
    return _encode(value).encode("utf-8")


def sha256_digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def identity(value: Any) -> str:
    return sha256_digest(canonical_json_bytes(value))


def validate_digest(digest: str) -> None:
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError("Invalid sha256 digest")


@dataclass(frozen=True)
class DataRecord:
    task_id: str
    data: JsonObject
    files: dict[str, JsonObject] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a nonempty string")
        if not isinstance(self.data, dict):
            raise ValueError("data must be a JSON object")
        if not isinstance(self.files, dict):
            raise ValueError("files must be a mapping")
        for path, info in self.files.items():
            if not isinstance(path, str) or not path or not isinstance(info, dict):
                raise ValueError("Invalid file descriptor in record")
            validate_digest(str(info.get("digest", "")))


@dataclass
class ExecutionStats:
    before: int = 0
    after: int = 0
    duplicates: int = 0
    excluded: int = 0
    eligible: int = 0
    cache_hits: int = 0
    retries: int = 0
    business_failures: int = 0
    infra_failures: int = 0
