from __future__ import annotations

import copy

from examples.swe.prefix_matchers import swe_prefix_matcher, swe_tool_id_prefix_matcher
from examples.swe.preprocessors import MergeSystemMessages

from areal.api import ModelResponse
from areal.experimental.openai.client import concat_prompt_token_ids_with_parent
from areal.experimental.openai.types import InteractionWithTokenLogpReward


def test_merge_system_messages_coalesces_and_moves_them_to_front() -> None:
    """Qwen should receive one leading system message from Anthropic blocks."""
    # Arrange
    messages = [
        {"role": "system", "content": "base"},
        {"role": "system", "content": "tools"},
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": "working"},
        {"role": "system", "content": ""},
        {"role": "user", "content": "continue"},
    ]

    # Act
    result = MergeSystemMessages()(messages)

    # Assert
    assert result == [
        {"role": "system", "content": "base\n\ntools"},
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": "working"},
        {"role": "user", "content": "continue"},
    ]


def test_merge_system_messages_leaves_conversation_without_system_unchanged() -> None:
    """The preprocessor should be a no-op when no system message is present."""
    # Arrange
    messages = [{"role": "user", "content": "hello"}]

    # Act
    result = MergeSystemMessages()(messages)

    # Assert
    assert result is messages


def test_merge_system_messages_keeps_mid_conversation_system_in_place_as_user() -> None:
    """Mid-conversation system messages must stay in place as user messages."""
    # Arrange
    messages = [
        {"role": "system", "content": "base"},
        {"role": "system", "content": "tools"},
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": "checking"},
        {"role": "tool", "tool_call_id": "call-1", "content": "ok"},
        {"role": "system", "content": "Task tools reminder"},
        {"role": "assistant", "content": "continuing"},
        {"role": "user", "content": "next"},
        {"role": "system", "content": "Background task finished"},
    ]
    snapshot = copy.deepcopy(messages)

    # Act
    result = MergeSystemMessages()(messages)

    # Assert
    assert result == [
        {"role": "system", "content": "base\n\ntools"},
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": "checking"},
        {"role": "tool", "tool_call_id": "call-1", "content": "ok"},
        {"role": "user", "content": "Task tools reminder"},
        {"role": "assistant", "content": "continuing"},
        {"role": "user", "content": "next"},
        {"role": "user", "content": "Background task finished"},
    ]
    # Original caller dicts must remain untouched.
    assert messages == snapshot


def test_merge_system_messages_preserves_swe_prefix_matching_across_reminders() -> None:
    """Repeated mid-conversation system reminders must not break prefix matching."""
    # Arrange
    preprocessor = MergeSystemMessages()
    turn1_raw = [
        {"role": "system", "content": "base"},
        {"role": "system", "content": "tools"},
        {"role": "user", "content": "solve case"},
    ]
    assistant1 = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "Bash", "arguments": '{"cmd":"ls"}'},
            }
        ],
    }
    tool1 = {"role": "tool", "tool_call_id": "call-1", "content": "answer.py"}
    turn2_raw = [
        *turn1_raw,
        assistant1,
        tool1,
        {"role": "system", "content": "Reminder #1: task tools"},
    ]
    assistant2 = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call-2",
                "type": "function",
                "function": {"name": "Bash", "arguments": '{"cmd":"python answer.py"}'},
            }
        ],
    }
    tool2 = {"role": "tool", "tool_call_id": "call-2", "content": "0"}
    turn3_raw = [
        *turn2_raw,
        assistant2,
        tool2,
        {"role": "system", "content": "Reminder #2: background job complete"},
    ]

    # Act
    turn1 = preprocessor(turn1_raw)
    turn2 = preprocessor(turn2_raw)
    turn3 = preprocessor(turn3_raw)

    # Assert
    assert (
        turn1[0]
        == turn2[0]
        == turn3[0]
        == {"role": "system", "content": "base\n\ntools"}
    )
    assert all(msg["role"] != "system" for msg in turn2[1:])
    assert all(msg["role"] != "system" for msg in turn3[1:])
    assert swe_prefix_matcher(turn1, turn2)
    assert swe_prefix_matcher(turn2, turn3)
    assert swe_prefix_matcher(turn1, turn3)
    assert swe_tool_id_prefix_matcher(turn1, turn2)
    assert swe_tool_id_prefix_matcher(turn2, turn3)


def test_merge_system_messages_concat_template_alignment_after_tool_and_user() -> None:
    """Demoted mid-conversation system messages work with strict Qwen concat templates."""

    class StrictQwenTemplateTokenizer:
        """Minimal tokenizer enforcing Qwen's index-0-only system rule and tool merging."""

        eos_token_id = 99
        _VOCAB = {
            "<|im_start|>": 1,
            "system": 2,
            "user": 3,
            "assistant": 4,
            "<tool_response>": 5,
            "</tool_response>": 6,
            "prompt": 10,
            "reply1": 11,
            "reply2": 12,
            "tool_out": 13,
            "rem_after_tool": 14,
            "user_followup": 15,
            "rem_after_user": 16,
        }

        def apply_chat_template(
            self, messages: list[dict], *, add_generation_prompt: bool, **kwargs
        ) -> list[int]:
            tokens: list[int] = []
            for idx, msg in enumerate(messages):
                role = msg["role"]
                content = msg.get("content", "")
                if role == "system" and idx != 0:
                    raise ValueError("System message must be at the beginning.")
                if role == "tool":
                    if idx == 0 or messages[idx - 1]["role"] != "tool":
                        tokens.extend(
                            [self._VOCAB["<|im_start|>"], self._VOCAB["user"]]
                        )
                    tokens.extend(
                        [
                            self._VOCAB["<tool_response>"],
                            self._VOCAB[content],
                            self._VOCAB["</tool_response>"],
                        ]
                    )
                    if idx == len(messages) - 1 or messages[idx + 1]["role"] != "tool":
                        tokens.append(self.eos_token_id)
                else:
                    tokens.extend(
                        [
                            self._VOCAB["<|im_start|>"],
                            self._VOCAB[role],
                            self._VOCAB[content],
                            self.eos_token_id,
                        ]
                    )
            if add_generation_prompt:
                tokens.extend([self._VOCAB["<|im_start|>"], self._VOCAB["assistant"]])
            return tokens

    # Arrange
    preprocessor = MergeSystemMessages()
    tokenizer = StrictQwenTemplateTokenizer()

    turn1 = preprocessor(
        [
            {"role": "system", "content": "prompt"},
            {"role": "user", "content": "prompt"},
        ]
    )
    turn1_input = tokenizer.apply_chat_template(turn1, add_generation_prompt=True)
    turn1_output = [11, tokenizer.eos_token_id]
    parent1 = InteractionWithTokenLogpReward(
        model_response=ModelResponse(
            input_tokens=turn1_input,
            output_tokens=turn1_output,
        ),
        messages=turn1,
        output_message_list=[{"role": "assistant", "content": "reply1"}],
    )

    # Turn 2 injects a mid-conversation system message right after a tool message.
    turn2_full = preprocessor(
        [
            {"role": "system", "content": "prompt"},
            {"role": "user", "content": "prompt"},
            {"role": "assistant", "content": "reply1"},
            {"role": "tool", "tool_call_id": "c1", "content": "tool_out"},
            {"role": "system", "content": "rem_after_tool"},
        ]
    )
    turn2_delta = turn2_full[len(turn1) + 1 :]
    turn2_concat = concat_prompt_token_ids_with_parent(
        turn2_delta, parent=parent1, tokenizer=tokenizer
    )
    assert turn2_concat == tokenizer.apply_chat_template(
        turn2_full, add_generation_prompt=True
    )

    # Turn 3 injects a mid-conversation system message right after a user message.
    parent2 = InteractionWithTokenLogpReward(
        model_response=ModelResponse(
            input_tokens=turn2_concat,
            output_tokens=[12, tokenizer.eos_token_id],
        ),
        messages=turn2_full,
        output_message_list=[{"role": "assistant", "content": "reply2"}],
        parent=parent1,
    )
    turn3_full = preprocessor(
        [
            {"role": "system", "content": "prompt"},
            {"role": "user", "content": "prompt"},
            {"role": "assistant", "content": "reply1"},
            {"role": "tool", "tool_call_id": "c1", "content": "tool_out"},
            {"role": "system", "content": "rem_after_tool"},
            {"role": "assistant", "content": "reply2"},
            {"role": "user", "content": "user_followup"},
            {"role": "system", "content": "rem_after_user"},
        ]
    )
    turn3_delta = turn3_full[len(turn2_full) + 1 :]
    turn3_concat = concat_prompt_token_ids_with_parent(
        turn3_delta, parent=parent2, tokenizer=tokenizer
    )
    assert turn3_concat == tokenizer.apply_chat_template(
        turn3_full, add_generation_prompt=True
    )


def test_merge_system_messages_edge_cases() -> None:
    """Cover empty list, no leading system, list content, and empty mid-conv drops."""
    preprocessor = MergeSystemMessages()

    # Empty message list returns input as-is.
    empty: list[dict] = []
    assert preprocessor(empty) is empty

    # No leading system message + mid-conversation system message must not
    # fabricate a leading system message.
    no_lead = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "system", "content": "mid reminder"},
        {"role": "system", "content": None},
        {"role": "system", "content": []},
    ]
    no_lead_snapshot = copy.deepcopy(no_lead)
    assert preprocessor(no_lead) == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "mid reminder"},
    ]
    assert no_lead == no_lead_snapshot

    # Non-string / structured list content in leading and mid-conversation system messages.
    structured = [
        {"role": "system", "content": [{"type": "text", "text": "block-a"}]},
        {"role": "system", "content": "plain-b"},
        {"role": "user", "content": "go"},
        {"role": "system", "content": [{"type": "text", "text": "mid-block"}]},
    ]
    structured_snapshot = copy.deepcopy(structured)
    assert preprocessor(structured) == [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "block-a"},
                {"type": "text", "text": "plain-b"},
            ],
        },
        {"role": "user", "content": "go"},
        {"role": "user", "content": [{"type": "text", "text": "mid-block"}]},
    ]
    assert structured == structured_snapshot

    # All-system messages coalesce into a single leading system message.
    all_sys = [
        {"role": "system", "content": "first"},
        {"role": "system", "content": ""},
        {"role": "system", "content": "second"},
    ]
    assert preprocessor(all_sys) == [{"role": "system", "content": "first\n\nsecond"}]
