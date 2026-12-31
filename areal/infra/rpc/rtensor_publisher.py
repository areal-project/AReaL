# SPDX-License-Identifier: Apache-2.0
"""Publish controller-owned CPU tensors to workers for a synchronous RPC."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Thread
from typing import Any

import torch
from flask import Flask
from torch.utils._pytree import KeyPath, MappingKey, tree_map_with_path
from werkzeug.serving import make_server

from areal.infra.rpc import rdma_tensor_batch as transport
from areal.infra.rpc import rtensor
from areal.infra.rpc.guard import data_blueprint
from areal.utils.network import format_hostport, gethostip

_GRID_KEYS = (MappingKey("image_grid_thw"), MappingKey("video_grid_thw"))


class RTensorPublisher:
    """Serve local shards in the process that owns the RTensor store.

    Like the worker data service, this requires a trusted job network. Only
    expose window transfers, bounded HTTP fallback and batch cleanup.
    """

    def __init__(self) -> None:
        transport.job_token()  # Fail before starting a server or dispatching workers.
        app = Flask(__name__, static_folder=None)
        # The controller owns immutable media until all workers finish the RPC.
        app.post("/data/rdma/resolve", defaults={"share_window": True})(
            data_blueprint.resolve_rdma_batch
        )
        app.post("/data/rdma/release")(data_blueprint.release_rdma_batch)
        app.post("/data/batch", defaults={"fallback_only": True})(
            data_blueprint.retrieve_batch_data_many
        )
        app.delete("/data/clear")(data_blueprint.clear_batch_data)
        host = gethostip()
        self._server = make_server(host, 0, app, threaded=True)
        self.address = format_hostport(host, self._server.server_port)
        self._thread = Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._thread.join()
        self._server.server_close()

    @contextmanager
    def publish(
        self, payload: Any, clear_batches: Callable[[Any], None]
    ) -> Iterator[Any]:
        """Preserve shapes and aliases, including during partial publication."""
        refs: dict[int, rtensor.RTensor] = {}

        def publish_tensor(path: KeyPath, tensor: Any) -> Any:
            if not isinstance(tensor, torch.Tensor):
                return tensor
            # All stages need grids for mRoPE. Keep them in the existing
            # broadcast instead of fetching small shards on the DP head.
            if path and path[-1] in _GRID_KEYS:
                return tensor
            key = id(tensor)
            if key not in refs:
                refs[key] = rtensor.RTensor.remotize(tensor, self.address)
            return refs[key]

        try:
            remote = tree_map_with_path(publish_tensor, payload)
            owned = list(refs.values())
            try:
                yield remote
            except BaseException as error:
                # A broken worker may fail both the training and cleanup RPCs.
                try:
                    clear_batches(owned)
                except Exception as cleanup_error:
                    error.add_note(f"RTensor cleanup also failed: {cleanup_error}")
                raise
            else:
                clear_batches(owned)
        finally:
            # Also reclaim local shards if publication or worker cleanup failed.
            for ref in refs.values():
                rtensor.remove(ref.shard.shard_id)
