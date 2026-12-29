"""Unit tests for SWE SFT thinking-mode classification."""

import importlib.util
import logging
import subprocess
import sys
import types
from pathlib import Path

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from areal.dataset.swe_sft.pipeline import _tokenize_samples


def _load_swe_modules():
    saved_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "areal" or name.startswith("areal.")
    }
    for name in list(sys.modules):
        if name == "areal" or name.startswith("areal."):
            del sys.modules[name]

    areal_module = types.ModuleType("areal")
    dataset_module = types.ModuleType("areal.dataset")
    dataset_module.__path__ = []
    swe_package = types.ModuleType("areal.dataset.swe_sft")
    swe_package.__path__ = []
    utils_module = types.ModuleType("areal.utils")
    utils_module.logging = logging
    areal_module.utils = utils_module
    sys.modules.setdefault("areal", areal_module)
    sys.modules.setdefault("areal.dataset", dataset_module)
    sys.modules.setdefault("areal.dataset.swe_sft", swe_package)
    sys.modules.setdefault("areal.utils", utils_module)

    package_path = Path(__file__).parents[1] / "areal" / "dataset" / "swe_sft"
    loaded = []
    try:
        for name in ("messages", "tokenization"):
            full_name = f"areal.dataset.swe_sft.{name}"
            spec = importlib.util.spec_from_file_location(
                full_name, package_path / f"{name}.py"
            )
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[full_name] = module
            spec.loader.exec_module(module)
            loaded.append(module)
    finally:
        for name in list(sys.modules):
            if name == "areal" or name.startswith("areal."):
                del sys.modules[name]
        sys.modules.update(saved_modules)
    return loaded


messages, tokenization = _load_swe_modules()
_clean_message = messages._clean_message
_msg_has_thinking = messages._msg_has_thinking
_prepare_trajectory = messages._prepare_trajectory
_split_and_filter = messages._split_and_filter
_add_bailing_v3_generation_tags = tokenization._add_bailing_v3_generation_tags
_dump_samples = tokenization._dump_samples
_patch_chat_template_for_training = tokenization._patch_chat_template_for_training
_render_tokenize_mask = tokenization._render_tokenize_mask
_tokenize_and_mask = tokenization._tokenize_and_mask
_TokenizeAndMask = tokenization._TokenizeAndMask


class _AdaptiveTokenizer:
    chat_template = "enable_thinking preserved_thinking = true preserved_thinking or x {% generation %}{% endgeneration %}"

    def __init__(self):
        self.enable_thinking = None

    def apply_chat_template(self, messages, *, tokenize, **kwargs):
        self.enable_thinking = kwargs.get("enable_thinking")
        rendered = []
        mask = []
        for message in messages:
            content = message.get("content") or ""
            if message.get("role") == "assistant":
                header = "<role>ASSISTANT</role>"
                body = f"{content}<|role_end|>"
                rendered.append(header + body)
                mask.extend([0] * len(header) + [1] * len(body))
            else:
                rendered.append(content)
                mask.extend([0] * len(content))
        text = "".join(rendered)
        if not tokenize:
            return text
        assert kwargs["return_dict"] is True
        assert kwargs["return_assistant_tokens_mask"] is True
        return {"input_ids": list(range(len(text))), "assistant_masks": mask}

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert add_special_tokens is False
        assert return_offsets_mapping is True
        return {
            "input_ids": list(range(len(text))),
            "offset_mapping": [(idx, idx + 1) for idx in range(len(text))],
        }


class _NativeMaskTokenizer:
    chat_template = "{% generation %}{% endgeneration %}"

    @staticmethod
    def _render(messages):
        text = ""
        mask = []
        for message in messages:
            content = message.get("content") or ""
            if message["role"] == "assistant":
                header = "<role>ASSISTANT</role>"
                body = content + "<|role_end|>"
                text += header + body
                mask.extend([0] * len(header) + [1] * len(body))
            else:
                body = content + "<|role_end|>"
                text += body
                mask.extend([0] * len(body))
        return text, mask

    def apply_chat_template(self, messages, *, tokenize, **kwargs):
        text, mask = self._render(messages)
        if not tokenize:
            return text
        assert kwargs["return_dict"] is True
        assert kwargs["return_assistant_tokens_mask"] is True
        return {"input_ids": list(range(len(text))), "assistant_masks": mask}

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        return {
            "input_ids": list(range(len(text))),
            "offset_mapping": [(idx, idx + 1) for idx in range(len(text))],
        }


class _CountingNativeMaskTokenizer(_NativeMaskTokenizer):
    def __init__(self):
        self.apply_modes = []
        self.offset_tokenizations = 0

    def apply_chat_template(self, messages, *, tokenize, **kwargs):
        self.apply_modes.append(tokenize)
        return super().apply_chat_template(messages, tokenize=tokenize, **kwargs)

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        self.offset_tokenizations += 1
        return super().__call__(
            text,
            add_special_tokens=add_special_tokens,
            return_offsets_mapping=return_offsets_mapping,
        )


class _JinjaCharTokenizer:
    """Render real Transformers chat templates with character-level tokens."""

    def __init__(self, chat_template):
        self.chat_template = chat_template

    def apply_chat_template(self, messages, *, tokenize, **kwargs):
        return_mask = kwargs.pop("return_assistant_tokens_mask", False)
        kwargs.pop("return_dict", None)
        tools = kwargs.pop("tools", None)
        rendered, generation_indices = render_jinja_template(
            conversations=[messages],
            tools=tools,
            chat_template=self.chat_template,
            return_assistant_tokens_mask=return_mask,
            **kwargs,
        )
        text = rendered[0]
        if not tokenize:
            return text

        mask = [0] * len(text)
        for start, end in generation_indices[0]:
            mask[start:end] = [1] * (end - start)
        return {"input_ids": list(range(len(text))), "assistant_masks": mask}

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert add_special_tokens is False
        assert return_offsets_mapping is True
        return {
            "input_ids": list(range(len(text))),
            "offset_mapping": [(idx, idx + 1) for idx in range(len(text))],
        }


_NATIVE_QWEN35_TEMPLATE = r"""
{%- set ns = namespace(last_query_index=messages|length - 1) %}
{%- for message in messages %}
    {%- set content = message.content|trim %}
    {%- if message.role == "user" %}
        {{- '<|im_start|>user\n' + content + '<|im_end|>\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- endif %}
        {%- set reasoning_content = reasoning_content|trim %}
        {%- if preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content + '\n</think>\n\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
        {%- for tool_call in message.tool_calls|default([]) %}
            {{- '<tool_call>' + tool_call.name }}
            {%- for key, value in tool_call.arguments|items %}
                {{- key + '=' + value }}
            {%- endfor %}
            {{- '</tool_call>' }}
        {%- endfor %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {{- '<tool_response>' + content + '</tool_response>' }}
    {%- endif %}
{%- endfor %}
"""


@pytest.mark.parametrize("reasoning", ["", "inspect the code"])
def test_native_qwen35_thinking_and_tool_calls_have_structural_masks(reasoning):
    tokenizer = _JinjaCharTokenizer(_NATIVE_QWEN35_TEMPLATE)
    _patch_chat_template_for_training(tokenizer)
    patched = tokenizer.chat_template
    _patch_chat_template_for_training(tokenizer)
    assert tokenizer.chat_template == patched
    conversation = [
        {"role": "user", "content": "fix the bug"},
        {
            "role": "assistant",
            "content": f"<think>{reasoning}</think>answer",
            "tool_calls": [{"name": "read", "arguments": {"path": "main.py"}}],
        },
    ]
    rendered, spans = render_jinja_template(
        conversations=[conversation],
        chat_template=patched,
        return_assistant_tokens_mask=True,
    )
    assert rendered[0].count("<think>") == 1
    assert rendered[0].count("</think>") == 1
    start, end = spans[0][0]
    assert rendered[0][start:end] == (
        f"<think>\n{reasoning}\n</think>\n\nanswer"
        "<tool_call>readpath=main.py</tool_call><|im_end|>\n"
    )


def test_native_qwen35_unknown_template_revision_fails_closed():
    tokenizer = _JinjaCharTokenizer(
        _NATIVE_QWEN35_TEMPLATE.replace(
            "reasoning_content|trim", "reasoning_content | trim"
        )
    )
    with pytest.raises(ValueError, match="supported reasoning"):
        _patch_chat_template_for_training(tokenizer)


def _legacy_template(family):
    if family == "Qwen3":
        user_render = (
            "        {{- '<|im_start|>user\\n' + message.content + '<|im_end|>\\n' }}\n"
        )
        old_block = tokenization._QWEN3_OLD_BLOCK
        assistant_end = "        {{- '<|im_end|>\\n' }}\n"
    else:
        user_render = (
            "        {{- '<role>HUMAN</role>' + message.content + '<|role_end|>' }}\n"
        )
        old_block = (
            tokenization._BAILING_CURRENT_OLD_BLOCK
            if family == "BailingCurrent"
            else tokenization._BAILING_OLD_BLOCK
        )
        assistant_end = "        {{- '<|role_end|>' }}\n"

    return (
        "{%- set ns = namespace(last_query_index=-1) %}\n"
        "{%- for message in messages %}\n"
        '    {%- if message.role == "user" %}\n'
        + user_render
        + '    {%- elif message.role == "assistant" %}\n'
        + "        {%- set content = message.content %}\n"
        + "        {%- set reasoning_content = '' %}\n"
        + "        "
        + old_block
        + "\n"
        + "        {%- if message.tool_calls %}\n"
        + "            {{- '<tool_call>' + message.tool_calls[0].function.name "
        + "+ '</tool_call>' }}\n"
        + "        {%- endif %}\n"
        + assistant_end
        + '    {%- elif message.role == "tool" %}\n'
        + "        {{- message.content }}\n"
        + "    {%- endif %}\n"
        + "{%- endfor %}"
    )


def _bailing_v3_template():
    return r"""{% set preserved_thinking = true %}
{%- set ns = namespace(last_query_index=-1) %}
{%- for message in messages %}
    {%- if message.role == "user" %}
        {{- '<role>HUMAN</role>' + message.content + '<|role_end|>' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- set content = message.content %}
        {%- if preserved_thinking or loop.index0 > ns.last_query_index %}
            {%- if reasoning_content != '' %}
                {{- '<role>ASSISTANT</role>' + '\n<think>' + reasoning_content.strip('\n') + '</think>' + content.lstrip('\n') }}
            {%- else %}
                {{- '<role>ASSISTANT</role>\n<think></think>' + content }}
            {%- endif %}
        {%- else %}
            {{- '<role>ASSISTANT</role>\n<think></think>' + content }}
        {%- endif %}
        {%- if message.tool_calls %}
            {{- '<tool_call>' + message.tool_calls[0].function.name + '</tool_call>' }}
        {%- endif %}
        {{- '<|role_end|>' }}
    {%- elif message.role == "tool" %}
        {{- message.content }}
    {%- endif %}
{%- endfor %}"""


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ({"role": "user", "content": "<think>reasoning</think>"}, False),
        ({"role": "assistant", "content": "answer"}, False),
        ({"role": "assistant", "content": "<think></think>answer"}, False),
        ({"role": "assistant", "content": "<thinking> \n </thinking>"}, False),
        (
            {
                "role": "assistant",
                "content": "<think></think><thinking>reasoning</thinking>",
            },
            True,
        ),
        ({"role": "assistant", "content": "", "reasoning_content": " \n "}, False),
        (
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "reasoning",
            },
            True,
        ),
    ],
)
def test_msg_has_thinking_requires_non_empty_reasoning(message, expected):
    # Act
    result = _msg_has_thinking(message)

    # Assert
    assert result is expected


def test_empty_inline_think_preserves_explicit_reasoning_through_cleaning():
    raw = [
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": "<think>\n</think>\nanswer",
            "reasoning_content": "why",
        },
    ]
    for turn in (_split_and_filter(raw)[0][0][-1], _prepare_trajectory(raw)[0][-1]):
        rendered = tokenization._split_ling_reasoning(turn)
        assert rendered["reasoning_content"].strip() == "why"
        assert rendered["content"] == "answer"


def test_split_and_filter_preserves_canonical_target_thinking():
    """Pair mode strips context thinking and preserves each target's thinking."""
    raw_messages = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "<think>first</think>tool step"},
        {"role": "user", "content": "continue"},
        {"role": "assistant", "content": "<think>second</think>summary"},
    ]

    pairs, n_errors, n_empty_calls, n_bare_calls = _split_and_filter(raw_messages)

    assert (n_errors, n_empty_calls, n_bare_calls) == (0, 0, 0)
    assert len(pairs) == 2
    assert "<think>first</think>" in pairs[0][-1]["content"]
    assert "<think>" not in pairs[1][1]["content"]
    assert "<think>second</think>" in pairs[1][-1]["content"]


def test_prepare_trajectory_preserves_thinking_and_masks_errors():
    """Trajectory mode retains canonical targets while masking error segments."""
    raw_messages = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "<think>reason</think>call"},
        {"role": "tool", "content": "failed", "is_error": True},
        {"role": "user", "content": "recover"},
        {"role": "assistant", "content": "summary"},
    ]

    cleaned, masked, n_errors, n_empty_calls, n_bare_calls = _prepare_trajectory(
        raw_messages
    )

    assert masked == [0]
    assert (n_errors, n_empty_calls, n_bare_calls) == (1, 0, 0)
    assert "<think>reason</think>" in cleaned[1]["content"]
    assert cleaned[4]["content"].startswith("<think>\n</think>")


@pytest.mark.parametrize("with_tool_calls", [False, True])
def test_clean_message_inlines_reasoning_when_content_is_none(with_tool_calls):
    """Real separate reasoning must not be paired with an injected empty block."""
    raw = {
        "role": "assistant",
        "content": None,
        "reasoning_content": "inspect the failure",
    }
    if with_tool_calls:
        raw["tool_calls"] = [
            {"function": {"name": "inspect", "arguments": {"path": "log"}}}
        ]

    cleaned = _clean_message(
        raw,
        strip_thinking=False,
        ensure_thinking=True,
    )

    assert cleaned["content"] == "<think>\ninspect the failure\n</think>"
    assert cleaned["content"].count("<think>") == 1
    assert "reasoning_content" not in cleaned
    assert bool(cleaned.get("tool_calls")) is with_tool_calls


def test_tokenize_and_mask_sets_adaptive_mode_per_trajectory():
    # Arrange
    empty_thinking = _clean_message(
        {"role": "assistant", "content": "answer"},
        strip_thinking=False,
        ensure_thinking=True,
    )
    real_thinking = _clean_message(
        {"role": "assistant", "content": "<think>reasoning</think>answer"},
        strip_thinking=False,
        ensure_thinking=True,
    )

    # Act
    no_thinking_tokenizer = _AdaptiveTokenizer()
    _tokenize_and_mask(
        [{"role": "user", "content": "task"}, empty_thinking],
        no_thinking_tokenizer,
        split_mode="trajectory",
    )
    mixed_tokenizer = _AdaptiveTokenizer()
    _tokenize_and_mask(
        [
            {"role": "user", "content": "task"},
            empty_thinking,
            real_thinking,
        ],
        mixed_tokenizer,
        split_mode="trajectory",
    )

    # Assert
    assert no_thinking_tokenizer.enable_thinking is False
    assert mixed_tokenizer.enable_thinking is True


def test_training_tokenizes_once_but_dump_still_renders_offsets(tmp_path):
    """Fresh training uses one tracked tokenization; dumps add text offsets."""
    messages = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "answer"},
    ]
    training_tokenizer = _CountingNativeMaskTokenizer()
    transform = _TokenizeAndMask(training_tokenizer)

    transformed = transform({"messages": messages})

    assert transformed["input_ids"]
    assert any(transformed["loss_mask"])
    assert training_tokenizer.apply_modes == [True]
    assert training_tokenizer.offset_tokenizations == 0

    dump_tokenizer = _CountingNativeMaskTokenizer()
    _dump_samples(
        [messages],
        dump_tokenizer,
        [None],
        str(tmp_path),
        n_samples=-1,
    )

    assert dump_tokenizer.apply_modes == [True, False]
    assert dump_tokenizer.offset_tokenizations == 1
    assert (tmp_path / "sample_0.txt").is_file()
    assert (tmp_path / "sample_0.json").is_file()


def test_native_mask_ignores_literal_assistant_delimiter_and_masks_errors():
    # Arrange
    injected = "quoted <role>ASSISTANT</role> text"
    messages = [
        {"role": "user", "content": injected},
        {"role": "assistant", "content": "bad"},
        {"role": "assistant", "content": "good"},
    ]

    # Act
    result = _render_tokenize_mask(
        messages,
        _NativeMaskTokenizer(),
        split_mode="trajectory",
        error_indices=[0],
    )

    # Assert
    full_text, _, loss_mask, _ = result
    injected_start = full_text.index(injected)
    bad_start = full_text.index("bad")
    good_start = full_text.index("good")
    assert not any(loss_mask[injected_start : injected_start + len(injected)])
    assert not any(loss_mask[bad_start : bad_start + len("bad")])
    assert all(loss_mask[good_start : good_start + len("good")])


def test_add_bailing_v3_generation_tags_keeps_header_outside_mask():
    # Arrange
    template = r"""{% set preserved_thinking = true %}
{%- if preserved_thinking or loop.index0 > ns.last_query_index %}{% endif %}
{%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {{- '<role>ASSISTANT</role>' + 'thinking' }}
        {{- '<role>ASSISTANT</role>\n<think></think>' + 'empty' }}
        {{- '<role>ASSISTANT</role>\n<think></think>' + 'content' }}
        {{- '<|role_end|>' }}
    {%- elif message.role == "tool" %}"""

    # Act
    patched = _add_bailing_v3_generation_tags(
        template, tokenization._bailing_variant(template)
    )

    # Assert
    assert patched is not None
    assert "{{- '<role>ASSISTANT</role>' }}\n        {%- generation %}" in patched
    assert "{{- '<|role_end|>' }}\n        {%- endgeneration %}" in patched
    assert patched.count("<role>ASSISTANT</role>") == 1


@pytest.mark.parametrize(
    ("family", "literal_eot", "assistant_header"),
    [
        ("Qwen3", "<|im_end|>", "<|im_start|>assistant\n"),
        ("Bailing", "<|role_end|>", "<role>ASSISTANT</role>"),
        ("BailingCurrent", "<|role_end|>", "<role>ASSISTANT</role>"),
    ],
)
@pytest.mark.parametrize("split_mode", ["pair", "trajectory"])
def test_training_patch_is_idempotent_and_masks_literal_delimiters(
    family,
    literal_eot,
    assistant_header,
    split_mode,
):
    tokenizer = _JinjaCharTokenizer(_legacy_template(family))
    payload = f"before {literal_eot} after"
    messages = [
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": payload,
            "tool_calls": [{"function": {"name": "run", "arguments": "{}"}}],
        },
    ]
    rendered_before = tokenizer.apply_chat_template(messages, tokenize=False)

    _patch_chat_template_for_training(tokenizer)
    rendered_after = tokenizer.apply_chat_template(messages, tokenize=False)
    once_patched = tokenizer.chat_template
    _patch_chat_template_for_training(tokenizer)

    assert rendered_after == rendered_before
    assert tokenizer.chat_template == once_patched
    assert tokenizer.chat_template.count(tokenization._TRAINING_PATCH_MARKER) == 1

    result = _render_tokenize_mask(
        messages,
        tokenizer,
        split_mode=split_mode,
    )
    assert result is not None
    full_text, _, loss_mask, _ = result
    payload_start = full_text.index(payload)
    tool_call = "<tool_call>run</tool_call>"
    tool_call_start = full_text.index(tool_call)
    header_start = full_text.index(assistant_header)
    real_eot_start = full_text.rindex(literal_eot)
    assert not any(loss_mask[header_start : header_start + len(assistant_header)])
    assert all(loss_mask[payload_start : payload_start + len(payload)])
    assert all(loss_mask[tool_call_start : tool_call_start + len(tool_call)])
    assert all(loss_mask[real_eot_start : real_eot_start + len(literal_eot)])


def test_bailing_v3_training_patch_is_idempotent():
    tokenizer = _JinjaCharTokenizer(_bailing_v3_template())
    payload = "before <|role_end|> after"
    messages = [
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": payload,
            "tool_calls": [{"function": {"name": "run", "arguments": "{}"}}],
        },
    ]
    rendered_before = tokenizer.apply_chat_template(messages, tokenize=False)

    _patch_chat_template_for_training(tokenizer)
    rendered_after = tokenizer.apply_chat_template(messages, tokenize=False)
    once_patched = tokenizer.chat_template
    _patch_chat_template_for_training(tokenizer)

    assert rendered_after == rendered_before
    assert tokenizer.chat_template == once_patched
    assert tokenizer.chat_template.count(tokenization._TRAINING_PATCH_MARKER) == 1

    result = _render_tokenize_mask(messages, tokenizer, split_mode="trajectory")
    assert result is not None
    full_text, _, loss_mask, _ = result
    header = "<role>ASSISTANT</role>"
    tool_call = "<tool_call>run</tool_call>"
    header_start = full_text.index(header)
    payload_start = full_text.index(payload)
    tool_call_start = full_text.index(tool_call)
    real_eot_start = full_text.rindex("<|role_end|>")
    assert not any(loss_mask[header_start : header_start + len(header)])
    assert all(loss_mask[payload_start : payload_start + len(payload)])
    assert all(loss_mask[tool_call_start : tool_call_start + len(tool_call)])
    assert all(loss_mask[real_eot_start : real_eot_start + len("<|role_end|>")])


def test_bailing_v3_training_patch_rejects_unverified_generation_layout():
    partial = _bailing_v3_template().replace(
        tokenization._BAILING_V3_ASSISTANT_START,
        '{%- elif message.role == "assistant" %}\n'
        "        {%- generation %}{%- endgeneration %}\n"
        "        {%- set reasoning_content = '' %}",
        1,
    )
    tokenizer = types.SimpleNamespace(chat_template=partial)

    with pytest.raises(ValueError, match="does not match the verified"):
        _patch_chat_template_for_training(tokenizer)


def test_render_tokenize_mask_rejects_delimiter_only_template():
    tokenizer = _JinjaCharTokenizer("{{ messages[0].content }}")

    with pytest.raises(ValueError, match="Jinja generation tracking"):
        _render_tokenize_mask(
            [{"role": "assistant", "content": "answer"}],
            tokenizer,
        )


def test_tokenize_samples_filters_rows_without_supervised_tokens():
    tokenizer = _NativeMaskTokenizer()
    messages = [
        [
            {"role": "user", "content": "bad task"},
            {"role": "assistant", "content": "bad answer"},
        ],
        [
            {"role": "user", "content": "good task"},
            {"role": "assistant", "content": "good answer"},
        ],
    ]

    dataset = _tokenize_samples(
        messages,
        [None, None],
        tokenizer,
        split_mode="trajectory",
        error_indices_list=[[0], []],
        num_proc=1,
    )

    assert len(dataset) == 1
    assert any(dataset[0]["loss_mask"])


def test_tokenize_samples_rejects_dataset_without_supervised_tokens():
    with pytest.raises(ValueError, match="no samples with a non-empty"):
        _tokenize_samples(
            [
                [
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "answer"},
                ]
            ],
            [None],
            _NativeMaskTokenizer(),
            split_mode="trajectory",
            error_indices_list=[[0]],
            num_proc=1,
        )


def test_swe_sft_cli_help_starts_successfully():
    result = subprocess.run(
        [sys.executable, "-m", "areal.dataset.swe_sft", "--help"],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "Verify SWE SFT pair generation" in result.stdout


def _ling32_template():
    template = _bailing_v3_template().replace("preserved_thinking", "preserve_thinking")
    template = template.replace(
        "{%- set content = message.content %}",
        """{%- if message.reasoning_content is string and message.reasoning_content != '' %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- elif '</think>' in content %}
            {%- set reasoning_content = content.split('</think>')[0].split('<think>')[-1] %}
            {%- set content = content.split('</think>')[-1] %}
        {%- endif %}""",
    )
    return (
        "{%- macro render_content(content, count) %}{{ content }}{% endmacro %}"
        + template.replace(
            "        {%- set reasoning_content = '' %}",
            "        {%- set content = render_content(message.content, true) %}\n        {%- set reasoning_content = '' %}",
        )
    )


@pytest.mark.parametrize(
    "prefix,separate,expected",
    [
        ("  <thinking>why</thinking>", "other", "why"),
        ("<think>why</think>", None, "why"),
        ("<think> </think>", "derive", "derive"),
        ("<think></think>", None, ""),
        ("", None, ""),
    ],
)
@pytest.mark.parametrize("empty", ["''", '""'])
def test_ling32_preserves_literal_think_tags_in_supervised_answer(
    prefix, separate, expected, empty
):
    template = _ling32_template().replace(
        "message.reasoning_content != ''", f"message.reasoning_content != {empty}"
    )
    tokenizer = _JinjaCharTokenizer("{# enable_thinking #}" + template)
    _patch_chat_template_for_training(tokenizer)
    answer = "Use <think>demo</think> in XML"
    message = dict(
        role="assistant", content=prefix + answer, reasoning_content=separate
    )
    rendered, _, mask, _ = _render_tokenize_mask([message], tokenizer)
    supervised = "".join(c for c, keep in zip(rendered, mask, strict=True) if keep)
    assert supervised == f"\n<think>{expected}</think>{answer}<|role_end|>"
    _, kwargs = tokenization._prepare_chat_template_call([message], tokenizer)
    assert kwargs["enable_thinking"] == bool(expected)
    assert message["content"] == prefix + answer


@pytest.mark.parametrize("mode", ["pair", "trajectory"])
def test_ling32_empty_thinking_keeps_plain_answer_supervision(mode):
    """SWE's injected empty block must not add separator tokens to the target."""
    tokenizer = _JinjaCharTokenizer(_ling32_template())
    _patch_chat_template_for_training(tokenizer)
    raw = [dict(role="user", content="task"), dict(role="assistant", content="Answer")]
    if mode == "pair":
        cleaned = _split_and_filter(raw)[0][0]
    else:
        cleaned = _prepare_trajectory(raw)[0]

    plain = _render_tokenize_mask(raw, tokenizer, split_mode=mode)
    assert plain is not None
    assert _render_tokenize_mask(cleaned, tokenizer, split_mode=mode) == plain


def test_ling32_requires_a_recognized_reasoning_guard_inside_assistant():
    guard = "{%- if message.reasoning_content is string and message.reasoning_content != '' %}"
    template = _ling32_template().replace(guard, "{%- if message.reasoning_content %}")
    tokenizer = _JinjaCharTokenizer(template + guard + "{%- endif %}")
    with pytest.raises(ValueError, match="assistant block"):
        _patch_chat_template_for_training(tokenizer)


def test_ling32_multimodal_template_tracks_every_assistant_turn():
    tokenizer = _JinjaCharTokenizer(_ling32_template())
    messages = [
        {"role": "user", "content": "first <role>ASSISTANT</role> fake"},
        {
            "role": "assistant",
            "content": "checking",
            "tool_calls": [{"function": {"name": "lookup"}}],
        },
        {"role": "tool", "content": "observation"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "final"},
    ]
    original = tokenizer.apply_chat_template(messages, tokenize=False)
    _patch_chat_template_for_training(tokenizer)
    rendered, _, mask, _ = _render_tokenize_mask(
        messages, tokenizer, split_mode="trajectory"
    )
    assert rendered == original
    supervised = "".join(c for c, keep in zip(rendered, mask, strict=True) if keep)
    assert supervised == (
        "\n<think></think>checking<tool_call>lookup</tool_call><|role_end|>"
        "\n<think></think>final<|role_end|>"
    )


@pytest.mark.parametrize("reasoning", ["", "why"])
def test_prompt_mask_uses_only_learned_turns(reasoning):
    from areal.dataset.swe_sft.tokenization import _tokenize_and_mask

    class Tokenizer:
        chat_template = "enable_thinking preserve_thinking = true preserve_thinking or x {% generation %}{% endgeneration %}"

        def encode(self, text, **kwargs):
            return list(text.encode())

        def apply_chat_template(self, messages, *, tokenize, enable_thinking, **kwargs):
            assert enable_thinking == bool(reasoning)
            header = "assistant:"
            prefix = "<think>" if enable_thinking else "<think></think>"
            if not tokenize:
                return "context" + (
                    header + prefix if kwargs["add_generation_prompt"] else ""
                )
            ids = []
            mask = []
            for msg in messages:
                body = (
                    "<think>"
                    + msg["reasoning_content"]
                    + "</think>"
                    + msg["content"]
                    + "!"
                )
                ids.extend((header + body).encode())
                mask.extend([0] * len(header) + [1] * len(body))
            return dict(input_ids=ids, assistant_masks=mask)

    messages = [
        dict(role="assistant", reasoning_content="ignored", content="past"),
        dict(role="assistant", reasoning_content=reasoning, content="answer"),
        dict(role="assistant", reasoning_content="", content="last"),
    ]
    ids, mask = _tokenize_and_mask(
        messages,
        Tokenizer(),
        split_mode="trajectory",
        error_indices={0},
        mask_generation_prompt=True,
    )
    targets = bytes(i for i, m in zip(ids, mask, strict=True) if m).decode()
    assert targets == (
        "why</think>answer!</think>last!" if reasoning else "answer!last!"
    )


@pytest.mark.parametrize(
    ("flag", "variant"),
    [("preserved_thinking", "bailing_v3"), ("preserve_thinking", "ling32")],
)
def test_adaptive_variant_requires_matching_assignment_and_branch(flag, variant):
    detect = tokenization._bailing_variant
    assert detect(_bailing_v3_template().replace("preserved_thinking", flag)) == variant
    assert detect(f"{flag} = true") is None
    assert detect(f"enable_thinking {flag} or other") is None
    assert detect("preserve_thinking is undefined or preserve_thinking is true") is None
