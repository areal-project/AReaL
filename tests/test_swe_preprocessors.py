from __future__ import annotations

from examples.swe.preprocessors import MergeSystemMessages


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


def test_strip_all_system_reminders_rewrites_text_parts_of_list_content() -> None:
    """Multimodal messages kept as lists must still have reminders stripped."""
    from examples.swe.preprocessors import StripAllSystemReminders

    # Arrange
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "before <system-reminder>volatile</system-reminder> after",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAA"},
                },
            ],
        }
    ]

    # Act
    result = StripAllSystemReminders()(messages)

    # Assert
    assert result[0]["content"][0] == {"type": "text", "text": "before  after"}
    assert result[0]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,AAA"},
    }


def test_normalize_system_reminder_rewrites_text_parts_of_list_content() -> None:
    """currentDate lines must be removed from list-content text parts too."""
    from examples.swe.preprocessors import NormalizeSystemReminder

    # Arrange
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "# currentDate\nToday's date is 2026-12-09.\nrest",
                },
            ],
        }
    ]

    # Act
    result = NormalizeSystemReminder()(messages)

    # Assert
    assert result[0]["content"][0] == {"type": "text", "text": "rest"}
