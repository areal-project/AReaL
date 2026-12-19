"""The colocate plugin patches SGLang internals, so it pins the versions it knows."""

from unittest import mock

import pytest

from areal.engine.awex.plugins import sglang_plugin


@pytest.fixture(autouse=True)
def wheel_install(monkeypatch):
    monkeypatch.setattr(sglang_plugin, "find_spec", lambda _: None)


def test_register_rejects_unverified_sglang_version():
    with mock.patch.object(
        sglang_plugin.pkg_version, "get_version", return_value="0.5.11"
    ):
        with pytest.raises(RuntimeError, match="0.5.11"):
            sglang_plugin.assert_supported_sglang_version()


def test_register_accepts_verified_sglang_versions():
    for version in sglang_plugin.SUPPORTED_SGLANG_VERSIONS:
        with mock.patch.object(
            sglang_plugin.pkg_version, "get_version", return_value=version
        ):
            sglang_plugin.assert_supported_sglang_version()


def test_error_names_the_supported_versions():
    with mock.patch.object(
        sglang_plugin.pkg_version, "get_version", return_value="0.4.0"
    ):
        with pytest.raises(RuntimeError) as excinfo:
            sglang_plugin.assert_supported_sglang_version()
    message = str(excinfo.value)
    for version in sglang_plugin.SUPPORTED_SGLANG_VERSIONS:
        assert version in message


def test_source_revision_takes_precedence_over_wheel_metadata(tmp_path, monkeypatch):
    origin = tmp_path / "python" / "sglang" / "__init__.py"
    monkeypatch.setattr(sglang_plugin, "find_spec", lambda _: mock.Mock(origin=origin))
    monkeypatch.setattr(sglang_plugin.pkg_version, "get_version", lambda _: "0.5.20")
    assert sglang_plugin._sglang_version() == "0.5.20"
    revision = tmp_path / "REVISION"
    revision.write_text("40ed760b140fdd70c9438becbd7f3d14a3f4519f\n")
    assert sglang_plugin._sglang_version() == "0.0.0.dev0+g40ed760b"
    sglang_plugin.assert_supported_sglang_version()
    revision.write_text("40ed760b" + "0" * 32)
    with pytest.raises(RuntimeError, match="source revision"):
        sglang_plugin.assert_supported_sglang_version()
