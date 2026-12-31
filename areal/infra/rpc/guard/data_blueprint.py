# SPDX-License-Identifier: Apache-2.0

"""Data Blueprint: RTensor ``/data/*`` storage endpoints.

Provides a Flask Blueprint that handles tensor shard storage and
retrieval via HTTP.  Used by any service that needs local tensor
storage accessible over the network (e.g., the RPC server).

Routes:

- ``PUT    /data/<shard_id>``  — store a single shard
- ``GET    /data/<shard_id>``  — retrieve a single shard
- ``POST   /data/batch``       — retrieve multiple shards
- ``POST   /data/rdma/resolve`` — lease a CPU tensor window
- ``POST   /data/rdma/release`` — acknowledge a completed window
- ``DELETE /data/clear``       — clear specified shards
"""

from __future__ import annotations

import traceback
from typing import Literal

import orjson
import torch
from flask import Blueprint, Response, jsonify, request
from pydantic import BaseModel, Field, ValidationError, field_validator

from areal.infra.rpc import rdma_tensor_batch as transport
from areal.infra.rpc import rtensor
from areal.infra.rpc.serialization import deserialize_value, serialize_value
from areal.utils import logging

logger = logging.getLogger("DataBP")

data_bp = Blueprint("data", __name__)


# ================================================================================
# Pydantic models for Data API
# ================================================================================


class ShardListRequest(BaseModel):
    """Base model for requests containing a list of shard IDs."""

    shard_ids: list[str]


class BatchShardRequest(ShardListRequest):
    """Request to retrieve multiple tensor shards."""

    max_response_bytes: int | None = Field(default=None, gt=0, strict=True)


class ResolveRequest(ShardListRequest):
    mode: Literal["shm", "rdma"]
    offset: int = Field(ge=0, strict=True)
    capacity: int = Field(gt=0, strict=True)
    versions: list[str] | None = None

    @field_validator("shard_ids")
    @classmethod
    def validate_ids(cls, ids: list[str]) -> list[str]:
        if not 0 < len(ids) <= transport.MAX_SHARDS or len(set(ids)) != len(ids):
            raise ValueError("Invalid shard count")
        return ids


class ReleaseRequest(BaseModel):
    lease: str = Field(pattern=r"^[0-9a-f]{32}$")


def _error(message: str, status: int) -> tuple[Response, int]:
    return jsonify({"status": "error", "message": message}), status


class ClearShardRequest(ShardListRequest):
    """Request to clear specific tensor shards."""


# ================================================================================
# Flask Blueprint Definition
# ================================================================================


@data_bp.route("/data/<shard_id>", methods=["PUT"])
def store_batch_data(shard_id: str):
    """Store batch data shard."""
    try:
        data_bytes = request.get_data()

        # Deserialize to get tensor (already on CPU)
        serialized_data = orjson.loads(data_bytes)
        data = deserialize_value(serialized_data)

        rtensor.store(shard_id, data)

        logger.debug(f"Stored batch shard {shard_id} (size={len(data_bytes)} bytes)")
        return jsonify({"status": "ok", "shard_id": shard_id})

    except Exception as e:
        logger.error(f"Error storing batch shard {shard_id}: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


@data_bp.route("/data/<shard_id>", methods=["GET"])
def retrieve_batch_data(shard_id: str):
    """Retrieve batch data shard."""
    logger.debug(f"Received data get request for shard {shard_id}")
    try:
        try:
            data = rtensor.fetch(shard_id)
        except KeyError:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": f"Shard {shard_id} not found",
                    }
                ),
                404,
            )

        serialized_data = serialize_value(data)
        data_bytes = orjson.dumps(serialized_data)

        logger.debug(f"Retrieved batch shard {shard_id} (size={len(data_bytes)} bytes)")
        return Response(data_bytes, mimetype="application/octet-stream")

    except Exception as e:
        logger.error(f"Error retrieving batch shard {shard_id}: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


@data_bp.route("/data/batch", methods=["POST"])
def retrieve_batch_data_many(*, fallback_only: bool = False):
    """Retrieve multiple batch data shards in one request."""
    try:
        raw_payload = request.get_json(silent=True) or {}

        # USE PYDANTIC MODEL FOR VALIDATION
        try:
            if not isinstance(raw_payload, dict):
                raise TypeError(
                    "Expected a JSON object, got " + type(raw_payload).__name__
                )
            payload_model = BatchShardRequest(**raw_payload)
        except (ValidationError, TypeError):
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "Expected JSON body with string list field 'shard_ids'",
                    }
                ),
                400,
            )
        limit = payload_model.max_response_bytes
        if fallback_only and limit is None:
            return _error(
                "RTensor delivery requires AREAL_RTENSOR_TRANSPORT=rdma on the actor",
                400,
            )
        shard_ids = payload_model.shard_ids  # use the validated data

        data = []
        missing_shard_ids = []
        for shard_id in shard_ids:
            try:
                data.append(rtensor.fetch(shard_id))
            except KeyError:
                missing_shard_ids.append(shard_id)

        if missing_shard_ids:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": ("One or more requested shards were not found"),
                        "missing_shard_ids": missing_shard_ids,
                    }
                ),
                400,
            )

        if limit is not None:
            limit = min(limit, transport.HTTP_MAX_BYTES)
            # Legacy JSON expands BF16 to FP32, then base64-encodes the bytes.
            wire_size = sum(
                4 * ((t.nbytes * (2 if t.dtype == torch.bfloat16 else 1) + 2) // 3)
                for t in data
            )
            if wire_size > limit:
                return _error("fallback exceeds wire budget", 413)

        serialized_data = serialize_value(data)
        data_bytes = orjson.dumps(serialized_data)
        if limit is not None and len(data_bytes) > limit:
            return _error("fallback exceeds wire budget", 413)
        logger.debug(
            "Retrieved %s batch shards (size=%s bytes)",
            len(shard_ids),
            len(data_bytes),
        )
        return Response(data_bytes, mimetype="application/octet-stream")

    except Exception as e:
        logger.error(f"Error retrieving batch shards: {e}\n{traceback.format_exc()}")
        return jsonify({"status": "error", "message": str(e)}), 500


@data_bp.route("/data/clear", methods=["DELETE"])
def clear_batch_data():
    """Clear specified batch data shards."""
    try:
        raw_data = request.get_json(silent=True) or {}

        # USE PYDANTIC MODEL FOR VALIDATION
        try:
            payload_model = ClearShardRequest(**raw_data)
        except ValidationError:
            return (
                jsonify(
                    {
                        "status": "error",
                        "message": "'shard_ids' must be a list",
                    }
                ),
                400,
            )
        shard_ids = payload_model.shard_ids  # use the validated data

        cleared_count = sum(rtensor.remove(sid) for sid in shard_ids)
        storage = rtensor.storage_stats()
        result = {
            "status": "ok",
            "cleared_count": cleared_count,
            **storage,
        }
        logger.info(f"Cleared {cleared_count} batch shards. Stats: {result}")
        return jsonify(result)

    except Exception as e:
        logger.error(f"Error clearing batch data: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


@data_bp.route("/data/rdma/resolve", methods=["POST"])
def resolve_rdma_batch(*, share_window: bool = False):
    """Offer one window of a batch on the requested data plane."""
    if not transport.authorized(request.headers.get(transport.AUTH_HEADER, "")):
        return _error("transport not available", 404)
    try:
        payload = ResolveRequest.model_validate(request.get_json(silent=True))
    except ValidationError:
        return _error("invalid transport request", 400)
    ids = payload.shard_ids
    try:
        tensors, versions = rtensor.fetch_versioned(ids)
    except KeyError:
        return _error("unknown shard", 404)
    if payload.offset and payload.versions != versions:
        return _error("shard version changed", 409)
    try:
        offer = transport.runtime.exports.offer(
            tensors,
            payload.mode,
            payload.offset,
            payload.capacity,
            versions=tuple(versions) if share_window else None,
        )
    except ValueError:
        return _error("invalid requested window", 400)
    except transport.ExportBusy:
        response, status = _error("export busy", 503)
        response.headers["Retry-After"] = "0"
        return response, status
    except (OSError, transport.RTensorTransportUnavailableError) as exc:
        logger.warning(
            "RTENSOR_OFFER_FAILED mode=%s reason=%s",
            payload.mode,
            transport.transfer_error_reason(exc),
        )
        return _error("no transfer window available", 503)
    return jsonify(dict(offer, ids=ids, versions=versions))


@data_bp.route("/data/rdma/release", methods=["POST"])
def release_rdma_batch():
    """Idempotent acknowledgement for exactly one completed lease."""
    if not transport.authorized(request.headers.get(transport.AUTH_HEADER, "")):
        return _error("transport not available", 404)
    try:
        payload = ReleaseRequest.model_validate(request.get_json(silent=True))
    except ValidationError:
        return _error("invalid release request", 400)
    if not transport.runtime.exports.release(payload.lease):
        return _error("unknown lease", 409)
    return jsonify({"status": "ok"})
