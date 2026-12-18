# SPDX-License-Identifier: Apache-2.0
"""Guard ownership of CPU frontends, independent of GPU replica lifetimes."""

import asyncio
import json
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from areal.utils.network import format_hostport


@dataclass
class Frontend:
    root: Path
    url: str
    owner: tuple[str, str, int]
    members: dict = field(default_factory=dict)


class FrontendPool:
    def __init__(self):
        self.frontends = {}
        self.lock = Lock()
        self.next_index = 0

    @asynccontextmanager
    async def _locked(self):
        # The controller can be called from multiple independent event loops.
        while not self.lock.acquire(blocking=False):
            await asyncio.sleep(0.02)
        try:
            yield
        finally:
            self.lock.release()

    async def acquire(self, controller, owner, args, env):
        config = {"tp_size": 1, "pp_size": 1, **(args or {})}
        for field_name in (
            "load_format",
            "base_gpu_id",
            "host",
            "port",
            "nnodes",
            "node_rank",
            "dist_init_addr",
        ):
            config.pop(field_name, None)
        family = json.dumps(config, sort_keys=True)
        async with self._locked():
            if family not in self.frontends:
                index = self.next_index
                self.next_index += 1
                role = "rollout-frontend"
                root = Path(
                    tempfile.mkdtemp(
                        prefix="frontend-", dir=env["AREAL_ELASTIC_EVENT_DIR"]
                    )
                )
                try:
                    host, port = await controller._async_fork_on_guard(
                        owner[0],
                        role,
                        index,
                        [
                            "python3",
                            "-m",
                            "areal.v2.inference_service.sglang.shared_frontend",
                            "--root",
                            str(root),
                        ],
                        service_env={
                            **env,
                            "AREAL_PEER_COPY_KEY": controller._peer_key,
                        },
                    )
                except BaseException:
                    shutil.rmtree(root)
                    raise
                front = Frontend(
                    root,
                    f"http://{format_hostport(host, port)}",
                    (owner[0], role, index),
                )
                self.frontends[family] = front
                controller._forked_services.append(front.owner)
            front = self.frontends[family]
            if owner not in front.members:
                directory = front.root / uuid.uuid4().hex
                directory.mkdir(mode=0o700)
                front.members[owner] = directory
            return {
                "AREAL_FRONT_GROUP": str(front.members[owner]),
                "AREAL_FRONT_URL": front.url,
                "AREAL_FRONT_TIMEOUT": str(controller.config.setup_timeout),
            }

    async def release(self, controller, owner):
        async with self._locked():
            for family, front in self.frontends.items():
                if owner not in front.members:
                    continue
                directory = front.members[owner]
                client = await controller._get_async_client()
                if len(front.members) == 1:
                    guard, role, index = front.owner
                    for ep in ("kill_forked_worker", "release_ports"):
                        res = await client.post(
                            f"{guard}/{ep}",
                            json={"role": role, "worker_index": index},
                            timeout=30,
                        )
                        if ep != "kill_forked_worker" or res.status_code != 404:
                            res.raise_for_status()
                    controller._forked_services.remove(front.owner)
                    del self.frontends[family]
                    shutil.rmtree(front.root)
                else:
                    res = await client.delete(
                        f"{front.url}/groups/{directory.name}",
                        headers={"x-areal-frontend-key": controller._peer_key},
                        timeout=30,
                    )
                    res.raise_for_status()
                    del front.members[owner]
                    shutil.rmtree(directory)
                return

    def cleanup_directories(self):
        for front in self.frontends.values():
            shutil.rmtree(front.root, ignore_errors=True)
        self.frontends.clear()
