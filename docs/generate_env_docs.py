#!/usr/bin/env python3
"""Generate both environment references without importing training backends."""

import runpy
from pathlib import Path
from typing import TYPE_CHECKING

import mdformat

if TYPE_CHECKING:
    from areal.utils.environ import Envs

DOCS = Path(__file__).resolve().parent
TITLES = {
    "Runtime": ("Runtime, paths and access", "运行环境、路径与访问控制"),
    "Cluster": ("Cluster and inference", "集群与推理"),
    "Training": ("Training and multimodal inputs", "训练与多模态输入"),
    "Diagnostics": ("Profiling, proxy and debugging", "性能分析、代理与调试"),
    "AWEX": ("AWEX weight synchronization", "AWEX 权重同步"),
    "DTE": ("DTE delta transfer", "DTE 增量传输"),
}


def render(envs: "Envs", zh: bool) -> str:
    intro = (
        """# 环境变量

请在启动前设置变量。内部变量通常由启动器或运行时注入。默认值一栏显示未设置时的行为，不会读取当前进程的配置。修改 `areal/utils/environ.py` 后运行
`python docs/generate_env_docs.py` 重新生成本页。

- 布尔值默认接受 `true`、`false`、`1`、`0`，不区分大小写。除另有说明外，无效值会告警并视为假。
- DTE 布尔值还接受 `yes`、`no`、`on`、`off`，并忽略首尾空白。优先读取主名称，再读取旧名称。除参数后缀列表外，跳过空值和纯空白值。
- Rank 过滤器支持 `0,2-4` 等列表和闭区间。未设置、空值或 `all` 表示全部 rank。
"""
        if zh
        else """# Environment variables

Set variables before launch. Launchers or runtime processes normally supply internal
values. Defaults describe unset behavior, not the generator's environment. Edit
`areal/utils/environ.py` and run `python docs/generate_env_docs.py` to regenerate this page.

- Booleans accept `true`, `false`, `1` and `0` case-insensitively. Unless noted, invalid values warn and count as false.
- DTE booleans also accept `yes`, `no`, `on` and `off` and trim whitespace. Primary names take precedence over legacy names. Blank values are skipped except for the parameter suffix list.
- Rank filters accept lists and inclusive ranges such as `0,2-4`. Unset, blank and `all` select every rank.
"""
    )
    header = (
        "变量 | 类型 | 默认值 | 旧名称 | 范围 | 说明"
        if zh
        else "Variable | Type | Default | Legacy name | Scope | Description"
    )
    lines = [intro]
    for category, fields in envs.by_category().items():
        lines.extend(
            [f"## {TITLES[category][zh]}", "", header, "---|---|---|---|---|---"]
        )
        for field in fields:
            kind = (
                type(field)
                .__name__.removeprefix("Env")
                .replace("RankFilter", "rank filter")
                .lower()
            )
            default = field.default_display
            if default is None:
                if callable(field.default):
                    raise ValueError(f"Missing default_display for {field.name}")
                default = '""' if field.default == "" else str(field.default)
            aliases = ", ".join(f"`{name}`" for name in field.fallback_names) or "—"
            scope = ("Internal", "内部") if field.internal else ("User", "用户")
            description = field.description_zh if zh else field.description
            lines.append(
                f"`{field.name}` | `{kind}` | `{default}` | {aliases} | {scope[zh]} | {description}"
            )
        lines.append("")
    return mdformat.text(
        "\n".join(lines),
        options={"wrap": 88},
        extensions=["gfm", "tables", "frontmatter"],
    )


def main() -> None:
    registry = runpy.run_path(str(DOCS.parent / "areal/utils/environ.py"))["envs"]
    for language in ("en", "zh"):
        output = DOCS / language / "reference/environment_variables.md"
        output.write_text(render(registry, language == "zh"), encoding="utf-8")


if __name__ == "__main__":
    main()
