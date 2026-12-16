# SPDX-License-Identifier: Apache-2.0

import json
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from examples.swe.ordered_matcher import (
    NormalizeOrderedToolArguments,
    match_swe_tool_prefix,
)

from areal.experimental.openai.cache import InteractionCache, default_prefix_matcher
from areal.experimental.openai.proxy import proxy_rollout_server as proxy
from areal.experimental.openai.types import (
    InteractionWithTokenLogpReward as Interaction,
)


def example():
    root = [
        {"role": "user", "content": "test"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "next"},
    ]
    calls = [
        {
            "type": "function",
            "id": name,
            "function": {
                "name": "search",
                "arguments": json.dumps(
                    {"z": {"b": flag, "a": 2}, "a": [1, 3]}, ensure_ascii=False
                ),
            },
        }
        for name, flag in [("a", True), ("b", False)]
    ]
    assistant = {
        "role": "assistant",
        "reasoning_content": "hidden",
        "content": "",
        "tool_calls": calls,
    }
    parent = [*root, assistant]
    child = NormalizeOrderedToolArguments()(deepcopy(parent))
    child[-1].pop("reasoning_content")
    child.extend(
        {"role": "tool", "tool_call_id": c["id"], "content": "result"} for c in calls
    )
    return parent, child


def test_only_argument_key_order_and_thinking():
    parent, child = example()
    saved = deepcopy((parent, child))
    assert not default_prefix_matcher(parent, child)
    assert match_swe_tool_prefix(parent, child)
    assert (parent, child) == saved
    assert not match_swe_tool_prefix(parent, parent[:-1])
    assert not match_swe_tool_prefix(parent, child[:-1])
    assert match_swe_tool_prefix(parent, parent)


@pytest.mark.parametrize(
    "change",
    [
        "id",
        "method",
        "type",
        "content",
        "root",
        "role",
        "extra_key",
        "bool_number",
        "array",
        "number_type",
        "switch_calls",
        "switch_results",
        "wrong_link",
        "remove_id",
        "duplicate_id",
        "old_tool_result",
    ],
)
def test_reject_changes(change):
    parent, child = example()
    assistant = child[3]
    calls = assistant["tool_calls"]
    fn = calls[0]["function"]
    if change == "id":
        calls[0]["id"] = "other"
    if change == "method":
        fn["name"] = "other"
    if change == "type":
        calls[0]["type"] = "other"
    if change == "content":
        assistant["content"] = "other"
    if change == "root":
        child[0]["content"] = "other"
    if change == "role":
        assistant["role"] = "tool"
    if change == "extra_key":
        assistant["unexpected"] = None
    if change == "bool_number":
        fn["arguments"] = fn["arguments"].replace("true", "1")
    if change == "array":
        fn["arguments"] = fn["arguments"].replace("[1, 3]", "[3, 1]")
    if change == "number_type":
        fn["arguments"] = fn["arguments"].replace("2,", "2.0,")
    if change == "switch_calls":
        calls.reverse()
    if change == "switch_results":
        child[-2:] = reversed(child[-2:])
    if change == "wrong_link":
        child[-1]["tool_call_id"] = "wrong"
    if change == "remove_id":
        calls[0].pop("id")
        parent[-1]["tool_calls"][0].pop("id")
    if change == "duplicate_id":
        calls[0]["id"] = parent[-1]["tool_calls"][0]["id"] = child[-2][
            "tool_call_id"
        ] = "b"
    if change == "old_tool_result":
        parent[2] = {"role": "tool", "content": "one", "tool_call_id": "old"}
        child[2] = {**parent[2], "content": "two"}
    assert not match_swe_tool_prefix(parent, child)


@pytest.mark.parametrize(
    "raw",
    [
        '{"b": 2, "b": 3, "a": 1}',
        '{"b": NaN, "a": 1}',
        '{"b": Infinity, "a": 1}',
        '{"b": 2.00000000000000000001, "a": 1}',
        "null",
        "[1,2]",
        "{invalid",
    ],
)
def test_fail_closed(raw):
    parent, child = example()
    parent[-1]["tool_calls"][0]["function"]["arguments"] = raw
    try:
        child[3]["tool_calls"][0]["function"]["arguments"] = json.dumps(
            json.loads(raw), sort_keys=True
        )
    except ValueError:
        pass
    assert not match_swe_tool_prefix(parent, child)


def test_rewind_and_retry_preserve_branches():
    cache = InteractionCache(prefix_matcher=match_swe_tool_prefix)

    def add(key, inputs, output):
        node = Interaction(
            messages=inputs, output_message_list=[output], chat_template_type="concat"
        )
        node.interaction_id = key
        cache[key] = node
        return node

    parent, child = example()
    root = add("root", parent[:1], parent[1])
    first = add("first", parent[:3], parent[3])
    retry_output = deepcopy(parent[3])
    retry_output["tool_calls"][0]["id"] = "retry-id"
    retry = add("retry", parent[:3], retry_output)
    assert first.parent is retry.parent is root
    chosen = add("chosen", child, {"role": "assistant", "content": "completed"})
    assert chosen.parent is first
    alternate = add(
        "alternate",
        [*parent[:2], {"role": "user", "content": "changed"}],
        {"role": "assistant", "content": "new"},
    )
    assert alternate.parent is root
    assert set(cache.export_interactions(style="concat")) == {
        "retry",
        "chosen",
        "alternate",
    }


@pytest.mark.parametrize("field", ["reasoning_content", "thinking"])
def test_only_assistant_reasoning_can_be_omitted(field):
    parent = [{"role": "assistant", "content": "answer", field: "private"}]
    child = [{"role": "assistant", "content": "answer"}]
    assert not default_prefix_matcher(parent, child)
    assert match_swe_tool_prefix(parent, child)
    parent[0]["role"] = child[0]["role"] = "user"
    assert not match_swe_tool_prefix(parent, child)


@pytest.mark.parametrize("field", ["reasoning_content", "thinking"])
def test_reasoning_identifies_retry_siblings(field):
    cache = InteractionCache(prefix_matcher=match_swe_tool_prefix)
    prompt = [{"role": "user", "content": "test"}]
    visible = {"role": "assistant", "content": "answer"}
    first = {**visible, field: "first"}
    second = {**visible, field: "second"}
    assert not match_swe_tool_prefix([first], [second])
    assert not match_swe_tool_prefix([visible], [first])
    for key, output in [("first", first), ("second", second)]:
        cache[key] = Interaction(
            messages=prompt, output_message_list=[output], chat_template_type="concat"
        )
    child = Interaction(
        messages=[*prompt, first, {"role": "user", "content": "next"}],
        chat_template_type="concat",
    )
    cache["child"] = child
    assert child.parent is cache["first"]


@pytest.mark.parametrize(
    "original, echoed, expected",
    [
        ('{"a": 2}', '{"a": 1, "a": 2}', False),
        ('{"a": 2.0}', '{"a": 2.0000000000000001}', False),
        ('{"a": 2}', '{"a": 2, "replace_all": false}', False),
        ('{"b": 2, "a": 1}', '{"a":1,"b":2}', True),
        ('{"z": {"b": 2, "a": 1}}', '{"z":{"a":1,"b":2}}', True),
    ],
)
def test_recipe_preserves_argument_identity(monkeypatch, original, echoed, expected):
    recipe = (
        Path(__file__).resolve().parents[1] / "examples/swe/rl/qwen4_35b_a3b/train.yaml"
    )
    config = yaml.safe_load(recipe.read_text())["rollout"]["agent"]
    processors = [
        proxy.import_from_string(path)() for path in config["message_preprocessors"]
    ]
    monkeypatch.setattr(proxy, "_message_preprocessors", processors)
    matcher = proxy.import_from_string(config["prefix_matcher"])
    parent, child = example()
    parent[-1]["tool_calls"][0]["function"] = {"name": "Edit", "arguments": original}
    child[3]["tool_calls"][0]["function"] = {"name": "Edit", "arguments": echoed}
    prepared = proxy._prepare_request_messages(child)
    assert matcher(parent, prepared) is expected
    if not expected:
        assert prepared[3]["tool_calls"][0]["function"]["arguments"] == echoed
