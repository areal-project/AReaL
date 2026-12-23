"""Use the existing Arena/RPC entry with dense Qwen SGLang options."""

import os
import sys
from pathlib import Path

from examples.arena.qwen38_flash_next import train_rl as flash_entry


def decorate_dense_controller(controller):
    initialize = controller.initialize

    def initialize_dense(**kwargs):
        server_args = dict(kwargs["server_args"])
        server_args.pop("ple_offload_embedding", None)
        # Keep the SGLang GDN defaults used by the successful dense-model run.
        return initialize(**{**kwargs, "server_args": server_args})

    controller.initialize = initialize_dense
    return flash_entry.decorate_proxy(controller)


def main():
    cleanup_manifest = os.environ.get("QWEN_CLEANUP_STREAMS_MANIFEST")

    def record_streams(streams):
        from areal.utils.fs import atomic_write_json

        atomic_write_json(
            Path(cleanup_manifest),
            {"stream_ids": sorted({s.stream_id for s in streams})},
        )

    flash_entry.main(
        sys.argv[1],
        sys.argv[2:],
        controller_decorator=decorate_dense_controller,
        on_streams_resolved=record_streams if cleanup_manifest is not None else None,
    )


if __name__ == "__main__":
    main()
