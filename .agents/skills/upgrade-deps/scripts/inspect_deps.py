# SPDX-License-Identifier: Apache-2.0
"""Read AReaL dependency declarations, locked variants and Python import sites."""

import argparse
import ast
import re
import tomllib
from collections.abc import Iterator
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
ROOT = SKILL.parents[2]
PACKAGES = {
    p.stem for p in (SKILL / "checklists").glob("*.md") if p.stem != "_TEMPLATE"
}


def _name(requirement: str) -> str:
    return re.sub(
        r"[-_.]+", "-", re.split(r"[^a-zA-Z0-9._-]", requirement.strip(), 1)[0]
    ).lower()


def declarations(manifest: dict, names: set[str]) -> Iterator[str]:
    project = manifest["project"]
    uv = manifest["tool"]["uv"]
    groups = {
        "project.dependencies": project["dependencies"],
        "tool.uv.override-dependencies": uv.get("override-dependencies", []),
    }
    for extra, requirements in project.get("optional-dependencies", {}).items():
        groups[f"project.optional-dependencies.{extra}"] = requirements
    for location, requirements in groups.items():
        for requirement in requirements:
            if _name(requirement) in names:
                yield f"{location}: {requirement}"
    for package, source in uv.get("sources", {}).items():
        if _name(package) in names:
            yield f"tool.uv.sources.{package}: {source}"
    for metadata in uv.get("dependency-metadata", []):
        owner = metadata["name"]
        if _name(owner) in names:
            yield f"tool.uv.dependency-metadata: {owner} {metadata.get('version', '')}"
        for requirement in metadata.get("requires-dist", []):
            if _name(requirement) in names:
                yield f"tool.uv.dependency-metadata ({owner} requires): {requirement}"


def resolutions(lock: dict, names: set[str]) -> Iterator[str]:
    for package in lock["package"]:
        name = package["name"]
        if _name(name) not in names:
            continue
        source = package["source"]
        markers = " OR ".join(package.get("resolution-markers", []))
        yield f"{name} {package['version']} {source} {markers}".rstrip()
        if "url" in source:
            for wheel in package.get("wheels", []):
                yield f"  {wheel['hash']}"


def imports(path: Path, modules: tuple[str, ...]) -> Iterator[tuple[int, str]]:
    tree = ast.parse(path.read_bytes(), filename=str(path))
    prefixes = tuple(m + "." for m in modules)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not node.level:
            names = [f"{node.module}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        if any(n in modules or n.startswith(prefixes) for n in names):
            yield node.lineno, ast.unparse(node)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", nargs="*", help="Checklist package names or torch")
    parser.add_argument(
        "--imports", action="store_true", help="Include direct Python imports"
    )
    args = parser.parse_args()
    supported = PACKAGES | {"torch"}
    names = set(args.packages) or supported
    if unknown := names - supported:
        parser.error(f"Unknown package(s): {', '.join(sorted(unknown))}")
    for suffix in ("", ".vllm"):
        for filename, read in (
            (f"pyproject{suffix}.toml", declarations),
            (f"uv{suffix}.lock", resolutions),
        ):
            print(f"\n[{filename}]")
            with (ROOT / filename).open("rb") as stream:
                for line in read(tomllib.load(stream), names):
                    print(line)
    if args.imports:
        # Include torch imports only when explicitly requested.
        selected = names if args.packages else PACKAGES
        modules = tuple(n.replace("-", ".") for n in selected)
        for directory in ("areal", "tests", "examples", "r3"):
            for path in sorted((ROOT / directory).rglob("*.py")):
                for number, statement in sorted(imports(path, modules)):
                    print(f"{path.relative_to(ROOT)}:{number}: {statement}")


if __name__ == "__main__":
    main()
