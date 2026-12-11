# SPDX-License-Identifier: Apache-2.0

"""Checkpoint RPC broadcasts reconstruct custom processors independently."""

import json
import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch.multiprocessing as mp


def _run_checkpoint_rpc(rank: int, root_path: str) -> None:
    root = Path(root_path)
    os.environ["HF_MODULES_CACHE"] = str(root / f"modules-{rank}")
    os.environ["AREAL_NODE_SHARED_VISION"] = "1"

    import torch.distributed as dist
    from flask import Flask
    from transformers import AutoProcessor, ProcessorMixin

    from areal.api.io_struct import SaveLoadMeta
    from areal.infra.rpc.guard import engine_blueprint as eb
    from areal.infra.rpc.guard.app import GuardState
    from areal.infra.rpc.serialization import serialize_value

    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'rendezvous'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )

    class Engine:
        initialized = True
        is_offload = False
        context_and_model_parallel_group = dist.group.WORLD

        def current_data_parallel_head(self):
            return 0

        def save(self, meta):
            assert isinstance(meta, SaveLoadMeta)
            if meta.processor is not None:
                assert isinstance(meta.processor, ProcessorMixin)
                assert meta.processor.marker == 23
                destination = Path(meta.path) / f"rank-{rank}"
                meta.processor.save_pretrained(destination)
                assert (destination / "processing_custom.py").is_file()
            return "ok"

        load = save

    eb.current_platform = SimpleNamespace(
        current_device=lambda: "cpu", device_type="cpu"
    )
    eb._engines = {"test": Engine()}
    app = Flask(__name__)
    app.config["guard_state"] = GuardState()
    app.register_blueprint(eb.engine_bp)
    processor = AutoProcessor.from_pretrained(root / "source", trust_remote_code=True)
    try:
        with app.test_client() as client:
            for method, keyword, with_processor, broadcast in [
                ("save", False, True, True),
                ("load", True, True, True),
                ("save", True, False, True),
                ("save", False, True, False),
            ]:
                meta = SaveLoadMeta(
                    path=str(root / f"{method}-{keyword}-{with_processor}-{broadcast}"),
                    weight_format="hf",
                    with_optim=False,
                    processor=processor if with_processor else None,
                )
                args, kwargs = [], {}
                if rank == 0 or not broadcast:
                    if keyword:
                        kwargs["meta"] = meta
                    else:
                        args.append(meta)
                response = client.post(
                    "/call",
                    json={
                        "engine_name": "test",
                        "method": method,
                        "args": serialize_value(args),
                        "kwargs": serialize_value(kwargs),
                        "rpc_meta": {"broadcast": broadcast},
                    },
                )
                assert response.status_code == 200, response.get_json()
                assert response.get_json()["result"] == "ok"
    finally:
        if eb._engine_thread is not None:
            eb._engine_work_queue.put(None)
            eb._engine_thread.join(timeout=5)
            assert not eb._engine_thread.is_alive()
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.ci
def test_custom_processor_checkpoint_rpc_across_ranks(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "processing_custom.py").write_text(
        "from transformers import ProcessorMixin\n\n"
        "class CustomProcessor(ProcessorMixin):\n"
        "    attributes = []\n"
        "    def __init__(self, marker=17, **kwargs):\n"
        "        super().__init__(**kwargs)\n"
        "        self.marker = marker\n"
    )
    (source / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "CustomProcessor",
                "auto_map": {"AutoProcessor": "processing_custom.CustomProcessor"},
                "marker": 23,
            }
        )
    )
    mp.spawn(_run_checkpoint_rpc, args=(str(tmp_path),), nprocs=2, join=True)
