# SPDX-License-Identifier: Apache-2.0

"""Opt-in CLI smoke tests. Run with python -m unittest tests.agent_clients."""

import asyncio
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".agents/skills"


class TestClientDiscovery(unittest.TestCase):
    def check_skills(self, records: list[dict], path_key: str) -> None:
        expected = {p.parent.name: p for p in SKILLS.glob("*/SKILL.md")}
        self.assertTrue(expected)
        discovered = []
        for entry in records:
            name = entry["name"]
            path = Path(entry[path_key]).resolve()
            if name not in expected and not path.is_relative_to(SKILLS):
                continue
            self.assertTrue(entry.get("enabled", True), f"{name} is disabled")
            self.assertEqual(path, expected.get(name), f"Unexpected source for {name}")
            if path_key == "location":
                body = path.read_text().split("---\n", 2)[2].strip()
                self.assertTrue(
                    entry["content"].strip() == body, f"Stale content for {name}"
                )
            discovered.append(name)
        self.assertCountEqual(discovered, expected.keys())

    def test_opencode(self) -> None:
        def debug(*args: str) -> dict | list:
            # Some builds truncate large JSON responses when stdout is a pipe.
            with tempfile.TemporaryFile() as output:
                subprocess.run(
                    ["opencode", "debug", *args, "--pure"],
                    cwd=ROOT,
                    stdout=output,
                    stderr=subprocess.PIPE,
                    check=True,
                    timeout=30,
                )
                output.seek(0)
                return json.load(output)

        self.check_skills(debug("skill"), "location")
        for adapter in (ROOT / ".opencode/agents").glob("*.md"):
            with self.subTest(role=adapter.stem):
                role = debug("agent", adapter.stem)
                self.assertEqual(role["mode"], "subagent")
                self.assertIn(f".agents/experts/{adapter.stem}.md", role["prompt"])
                self.assertTrue(role["tools"]["read"])
                self.assertFalse(role["tools"]["edit"])
                self.assertFalse(role["tools"]["write"])

    def test_codex(self) -> None:
        skills, agents = asyncio.run(_codex_discovery())
        self.check_skills(skills, "path")
        registered = {
            name: Path(role["config_file"]).resolve()
            for name, role in agents.items()
            if isinstance(role, dict) and role.get("config_file")
        }
        expected = ROOT / ".codex/agents/algorithm-expert.toml"
        self.assertEqual(
            registered.get("algorithm-expert"),
            expected,
            "Check project trust and the resolved Codex role config",
        )
        self.assertEqual(
            {name for name, path in registered.items() if path.is_relative_to(ROOT)},
            {"algorithm-expert"},
        )


async def _codex_discovery() -> tuple[list[dict], dict]:
    """Query the local app-server without creating a thread or starting a turn."""
    server = await asyncio.create_subprocess_exec(
        "codex",
        "app-server",
        cwd=ROOT,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        limit=4 * 1024 * 1024,
    )
    writer, reader = server.stdin, server.stdout
    assert writer is not None and reader is not None

    async def request(message_id: int, method: str, params: dict) -> dict:
        message = {"id": message_id, "method": method, "params": params}
        writer.write(json.dumps(message).encode() + b"\n")
        await writer.drain()
        async for line in reader:
            reply = json.loads(line)
            if reply.get("id") == message_id:
                if "error" in reply:
                    raise RuntimeError(
                        f"Codex rejected {method}: {reply['error']['message']}"
                    )
                return reply["result"]
        raise RuntimeError(f"Codex exited before replying to {method}")

    try:
        async with asyncio.timeout(30):
            await request(
                1, "initialize", {"clientInfo": {"name": "areal", "version": "1"}}
            )
            writer.write(b'{"method":"initialized"}\n')
            result = await request(
                2, "skills/list", {"cwds": [str(ROOT)], "forceReload": True}
            )
            config = await request(3, "config/read", {"cwd": str(ROOT)})
            return result["data"][0]["skills"], config["config"].get("agents") or {}
    finally:
        writer.close()
        try:
            await asyncio.wait_for(server.wait(), timeout=5)
        except TimeoutError:
            server.kill()
            await server.wait()
