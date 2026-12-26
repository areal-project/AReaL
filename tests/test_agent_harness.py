# SPDX-License-Identifier: Apache-2.0

"""Check the repository's agent entry points without starting a model or GPU job."""

import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / ".agents"
UPGRADE = SHARED / "skills/upgrade-deps"
INSPECT_DEPS = UPGRADE / "scripts/inspect_deps.py"


def _metadata(path: Path) -> dict:
    start, header, body = path.read_text().split("---\n", 2)
    if start or not body.strip():
        raise ValueError(f"Missing front matter or body in {path}")
    return yaml.safe_load(header)


class TestAgentHarness(unittest.TestCase):
    def test_claude_entry_points_resolve_to_shared_files(self) -> None:
        self.assertIn("@AGENTS.md", (ROOT / "CLAUDE.md").read_text().splitlines())
        for name in ("skills", "rules"):
            adapter = ROOT / ".claude" / name
            self.assertTrue(adapter.is_symlink(), adapter)
            self.assertFalse(adapter.readlink().is_absolute(), adapter)
            self.assertEqual(adapter.resolve(strict=True), SHARED / name)
        guide = (ROOT / "AGENTS.md").read_text()
        for rule in (SHARED / "rules").glob("*.md"):
            self.assertIn(f"({rule.relative_to(ROOT)})", guide)
            self.assertTrue(_metadata(rule)["paths"], rule)

    def test_distributed_rules_cover_model_collectives(self) -> None:
        # Collectives also live in nested model modules such as fsdp/ulysses.py.
        rule = _metadata(SHARED / "rules/distributed.md")
        self.assertIn("areal/models/**", rule["paths"])

    @unittest.skipUnless(
        shutil.which("jq") and shutil.which("bash"), "needs jq and bash"
    )
    def test_claude_post_edit_hook_routes_repo_files(self) -> None:
        config = json.loads((ROOT / ".claude/settings.json").read_text())
        event = config["hooks"]["PostToolUse"][0]
        for tool in ("Write", "Edit"):
            self.assertRegex(tool, event["matcher"])
        command = event["hooks"][0]["command"]
        with tempfile.TemporaryDirectory() as tmp:
            alias = Path(tmp) / "linked checkout"
            alias.symlink_to(ROOT, target_is_directory=True)
            self._check_hook_paths(command, alias)

    def _check_hook_paths(self, command: str, alias: Path) -> None:
        cases = {
            ROOT / "areal/experimental/models/archon/base.py": "references/archon.md",
            ROOT / "areal/engine/fsdp_engine.py": "references/fsdp.md",
            alias / "areal/engine/fsdp_engine.py": "references/fsdp.md",
            ROOT / "areal/engine/megatron_engine.py": "references/megatron.md",
            ROOT
            / "areal/engine/core/train_engine.py": "references/training-backends.md",
            ROOT / "areal/infra/scheduler/local.py": "references/launcher.md",
            ROOT / "areal/trainer/ppo/actor.py": "experts/algorithm-expert.md",
            # A nonexistent absolute parent would exit before the hook's path match.
            Path("areal/engine/fsdp_engine.py"): "references/fsdp.md",
            Path("docs/areal/engine/fsdp_engine.py"): None,
            ROOT / "docs/en/reference/ai_assisted_dev.md": None,
            ROOT / "README.md": None,
        }
        for path, guide in cases.items():
            with self.subTest(path=path):
                payload = {
                    "cwd": str(ROOT / "tests"),
                    "tool_input": {"file_path": str(path)},
                }
                result = subprocess.run(
                    ["bash", "-c", command],
                    cwd=ROOT / "tests",
                    env={**os.environ, "CLAUDE_PROJECT_DIR": str(ROOT)},
                    input=json.dumps(payload),
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=True,
                )
                if guide is None:
                    self.assertFalse(result.stdout.strip())
                    continue
                response = json.loads(result.stdout)["hookSpecificOutput"]
                self.assertEqual(response["hookEventName"], "PostToolUse")
                self.assertIn(f".agents/{guide}", response["additionalContext"])
                self.assertTrue((SHARED / guide).is_file())

    def test_skills_have_unique_discovery_names(self) -> None:
        skills = SHARED / "skills"
        for folder in skills.iterdir():
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            with self.subTest(skill=folder.name):
                info = _metadata(folder / "SKILL.md")
                self.assertEqual(info["name"], folder.name)
                self.assertLessEqual(len(folder.name), 64)
                self.assertRegex(folder.name, r"^[a-z0-9]+(-[a-z0-9]+)*$")
                self.assertTrue(info["description"].strip())
                for client in (".opencode", ".codex"):
                    self.assertFalse((ROOT / client / "skills" / folder.name).exists())
                command = ROOT / ".claude/commands" / f"{folder.name}.md"
                self.assertFalse(command.exists(), f"Command shadows skill: {command}")

    def test_agents_resolve_to_shared_instructions(self) -> None:
        config = ROOT / ".codex/config.toml"
        roles = tomllib.loads(config.read_text())["agents"]
        self.assertEqual(set(roles), {"algorithm-expert"})
        adapter = config.parent / roles["algorithm-expert"]["config_file"]
        self.assertEqual(set((config.parent / "agents").glob("*.toml")), {adapter})
        role = tomllib.loads(adapter.read_text())
        self.assertEqual(role["name"], "algorithm-expert")
        guide = SHARED / "experts/algorithm-expert.md"
        self.assertIn(
            guide.relative_to(ROOT).as_posix(), role["developer_instructions"]
        )
        self.assertTrue(guide.read_text().strip())

        for client in (".claude", ".opencode"):
            directory = ROOT / client / "agents"
            adapter = directory / "algorithm-expert.md"
            self.assertEqual(set(directory.glob("*.md")), {adapter})
            metadata = _metadata(adapter)
            self.assertTrue(metadata["description"].strip(), adapter)
            if client == ".claude":
                self.assertEqual(metadata["name"], adapter.stem)
                self.assertIn("Read", metadata["tools"], adapter)
            else:
                self.assertEqual(metadata["mode"], "subagent")
            self.assertIn(guide.relative_to(ROOT).as_posix(), adapter.read_text())

    def test_repo_paths_in_shared_guides_exist(self) -> None:
        # Only literal, repository-rooted paths. Omit patterns and template names.
        paths = [ROOT / "AGENTS.md", *SHARED.rglob("*.md")]
        pattern = (
            r"`((?:areal|tests|docs|examples|[.]agents|[.]github|[.]claude|"
            r"[.]codex|[.]opencode|scripts)/[A-Za-z0-9_./-]+)`"
        )
        for path in paths:
            for link in re.findall(pattern, path.read_text()):
                if "..." not in link:
                    self.assertTrue(
                        (ROOT / link).exists() or (path.parent / link).exists(),
                        f"{path}: {link}",
                    )

    def test_references_are_reachable_from_root_guide(self) -> None:
        # A reference is discoverable via links without being a registered agent.
        pending = [ROOT / "AGENTS.md"]
        seen = set()
        while pending:
            guide = pending.pop()
            if guide in seen:
                continue
            seen.add(guide)
            for link in re.findall(r"\]\(([^)]+)\)", guide.read_text()):
                if "://" in link:
                    continue
                target = (guide.parent / link.split("#")[0]).resolve()
                self.assertTrue(target.exists(), f"{guide}: {link}")
                if target.is_relative_to(SHARED) and target.suffix == ".md":
                    pending.append(target)
        self.assertFalse(set(SHARED.rglob("*.md")) - seen)

    def test_skill_resources_resolve_through_client_paths(self) -> None:
        for entry in (SHARED / "skills").rglob("*.md"):
            body = entry.read_text()
            # Commands in fenced blocks and inline examples run from the repo root.
            resources = {
                ROOT / link
                for link in re.findall(r"\bpython3?\s+([\w./-]+\.py)\b", body)
            }
            if entry.name == "SKILL.md":
                resources.update(
                    entry.parent / link
                    for link in re.findall(
                        r"(?:`|\]\()((?:references|checklists|scripts)/[\w./-]+|CHECKLIST_MAINTENANCE\.md)[`)]",
                        body,
                    )
                )
            for resource in resources:
                self.assertTrue(resource.is_file(), f"{entry}: {resource}")
                if not resource.is_relative_to(SHARED / "skills"):
                    continue
                alias = ROOT / ".claude" / resource.relative_to(SHARED)
                self.assertTrue(alias.samefile(resource), alias)

    def test_review_templates_cover_domain_signals(self) -> None:
        references = SHARED / "skills/review-pr/references"
        domains = (references / "review-pr-domains-and-signals.md").read_text()
        templates = (references / "review-pr-templates.md").read_text()
        signals = re.findall(
            r"^\| `(\w+)`\s*\|", domains.split("## Cross-Domain")[0], re.M
        )
        self.assertTrue(signals)
        self.assertCountEqual(
            signals,
            [
                name.strip()
                for row in re.findall(r"^Applicable signals: (.+)$", templates, re.M)
                for name in row.split(",")
            ],
        )

    def test_dependency_checklists_match_inspection_output(self) -> None:
        self._check_dependency_inspection(ROOT)

    def test_dependency_inspection_after_vllm_install(self) -> None:
        # The documented vLLM setup copies both variant files over the defaults.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(UPGRADE, root / UPGRADE.relative_to(ROOT))
            for filename in ("pyproject.vllm.toml", "uv.vllm.lock"):
                shutil.copyfile(ROOT / filename, root / filename)
                shutil.copyfile(ROOT / filename, root / filename.replace(".vllm", ""))
            self._check_dependency_inspection(root)

    def _check_dependency_inspection(self, root: Path) -> None:
        output = subprocess.run(
            [sys.executable, str(root / INSPECT_DEPS.relative_to(ROOT))],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
        sections = {}
        for block in output.strip().split("\n\n"):
            header, *lines = block.splitlines()
            sections[header] = [line for line in lines if not line.startswith(" ")]
        for manifest in ("pyproject.toml", "pyproject.vllm.toml"):
            self.assertTrue(sections[f"[{manifest}]"], manifest)
        packages = {"torch"}
        for path in (UPGRADE / "checklists").glob("*.md"):
            with self.subTest(checklist=path.name):
                metadata = _metadata(path)
                self.assertTrue(metadata["upstream_paths"])
                for source in metadata["upstream_paths"]:
                    self.assertFalse(
                        Path(source).is_absolute() or ".." in Path(source).parts, source
                    )
                if path.stem != "_TEMPLATE":
                    self.assertEqual(metadata["package"], path.stem)
                    packages.add(path.stem)

        # Compare each backend independently, including repeated platform resolutions.
        locked = set()
        backends = set()
        for filename in ("uv.lock", "uv.vllm.lock"):
            with self.subTest(lock=filename):
                lock = tomllib.loads((root / filename).read_text())
                project = next(p for p in lock["package"] if p["name"] == "areal")
                backends.update(
                    {"sglang", "vllm"} & project["optional-dependencies"].keys()
                )
                expected = [
                    (p["name"], p["version"])
                    for p in lock["package"]
                    if p["name"] in packages
                ]
                actual = [tuple(line.split()[:2]) for line in sections[f"[{filename}]"]]
                locked.update(name for name, _ in expected)
                self.assertCountEqual(actual, expected)
        # Only the backend-specific packages depend on which variants are present.
        self.assertEqual(locked, (packages - {"sglang", "vllm"}) | backends)

    def test_dependency_inspector_preserves_variants_and_imports(self) -> None:
        inspect = runpy.run_path(str(INSPECT_DEPS))
        packages = [
            {
                "name": "example",
                "version": "1",
                "source": {"url": "example.whl"},
                "wheels": [{"hash": "sha256:abc"}],
                "resolution-markers": ["linux"],
            },
            {
                "name": "example",
                "version": "1",
                "source": {"git": "example.git#def"},
                "resolution-markers": ["darwin"],
            },
        ]
        result = "\n".join(inspect["resolutions"]({"package": packages}, {"example"}))
        for item in ("sha256:abc", "example.git#def", "linux", "darwin"):
            self.assertIn(item, result)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "caller.py"
            path.write_text(
                "import megatron.core as core\n"
                "def load():\n"
                "    from megatron import core\n"
                "    from megatron.bridge import AutoBridge\n"
                "    from .megatron.core import local\n"
                "    import megatron.core_other\n"
            )
            matches = inspect["imports"](path, ("megatron.core",))
            self.assertEqual([line for line, _ in matches], [1, 3])
