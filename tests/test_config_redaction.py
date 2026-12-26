"""Tests for safe experiment configuration serialization."""

from areal.utils.config_utils import REDACTED_VALUE, redact_sensitive_config


def test_redact_sensitive_config_redacts_nested_credentials_only():
    """Credentials should be removed without hiding token-count configuration."""
    config = {
        "admin_api_key": "admin-secret",
        "arena": {"access_token": "arena-secret"},
        "workers": [{"password": "worker-secret", "max_tokens": 131072}],
        "tokenizer_path": "/models/tokenizer",
    }

    redacted = redact_sensitive_config(config)

    assert redacted == {
        "admin_api_key": REDACTED_VALUE,
        "arena": {"access_token": REDACTED_VALUE},
        "workers": [{"password": REDACTED_VALUE, "max_tokens": 131072}],
        "tokenizer_path": "/models/tokenizer",
    }
    assert config["admin_api_key"] == "admin-secret"


def test_redact_sensitive_config_preserves_empty_optional_credentials():
    """Empty optional credential fields should remain empty for readability."""
    config = {"wandb_api_key": "", "refresh_token": None}

    assert redact_sensitive_config(config) == config


def test_redact_sensitive_config_redacts_secret_access_keys():
    """Secret keys spelled with a suffix after "secret" are credentials too."""
    config = {
        "env_vars": {
            "AWS_ACCESS_KEY_ID": "AKIAEXAMPLE",
            "AWS_SECRET_ACCESS_KEY": "aws-secret",
            "SECRET_KEY": "app-secret",
            "secret_name": "my-k8s-secret",
        }
    }

    redacted = redact_sensitive_config(config)

    assert redacted["env_vars"]["AWS_SECRET_ACCESS_KEY"] == REDACTED_VALUE
    assert redacted["env_vars"]["SECRET_KEY"] == REDACTED_VALUE
    assert redacted["env_vars"]["AWS_ACCESS_KEY_ID"] == "AKIAEXAMPLE"
    assert redacted["env_vars"]["secret_name"] == "my-k8s-secret"
