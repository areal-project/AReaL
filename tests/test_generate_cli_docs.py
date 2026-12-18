from dataclasses import dataclass, field, fields

import pytest

from docs.generate_cli_docs import format_default_value, generate_cli_documentation


@dataclass
class _DefaultValueConfig:
    required: int
    optional_list: list[str] = field(default_factory=list)
    optional_dict: dict[str, str] = field(default_factory=dict)


@pytest.mark.parametrize(
    ("field_name", "expected"),
    [
        ("required", "**Required**"),
        ("optional_list", "`[]`"),
        ("optional_dict", "`{}`"),
    ],
)
def test_format_default_value_distinguishes_factories_from_required_fields(
    field_name: str, expected: str
):
    """Dataclass factories should render their value instead of Required."""
    field_by_name = {
        field_obj.name: field_obj for field_obj in fields(_DefaultValueConfig)
    }

    assert format_default_value(field_by_name[field_name]) == expected


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_cli_reference_shows_both_validation_formats_for_ppo_and_grpo(lang: str):
    doc = generate_cli_documentation(lang)

    for name in ("ppo", "grpo", "sft"):
        section = doc.split(f"(section-{name})=")[1].split("\n(section-", 1)[0]
        row = next(
            line
            for line in section.splitlines()
            if line.startswith("| `valid_dataset`")
        )
        assert "ValidDatasetConfig" in row
        assert ("RLValidDatasetConfig" in row) == (name != "sft")

    assert "valid_dataset.suites.aime24.n_samples" in doc
    assert "(section-validation-suite)=" in doc
