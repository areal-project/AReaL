# SPDX-License-Identifier: Apache-2.0
"""Offline tests that the RollPacker modules log through AReaL's loggers."""

from __future__ import annotations

import logging

import pytest

from tests.rollpacker._bootstrap import bootstrap

bootstrap()

from areal.rollpacker import (  # noqa: E402
    flow_control,
    prompt_stream,
    sampler,
    workflows,
)
from areal.utils import logging as areal_logging  # noqa: E402

MODULES = (flow_control, prompt_stream, sampler, workflows)


class _Collect(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.mark.parametrize("module", MODULES, ids=lambda module: module.__name__)
def test_rollpacker_logger_keeps_emitting_after_another_module_logs(module):
    """Test that the module's log records reach a handler in a training process."""
    # Arrange: AReaL's getLogger() replaces the root logger and the logger
    # registry on every call and configures no root handler, so a logger
    # created with the stdlib factory is left without one.
    areal_logging.getLogger("ProbeLaterModule")
    logger = module.logger
    collector = _Collect()
    logger.addHandler(collector)
    try:
        # Act
        logger.info("probe record of %s", logger.name)
        info_enabled = logger.isEnabledFor(logging.INFO)
    finally:
        logger.removeHandler(collector)

    # Assert: the logger is known to AReaL, owns the handler it was given and
    # still emits at INFO after the registry was replaced.
    assert logger.name in areal_logging.LOGGER_COLORS_EXACT
    assert logger.handlers
    assert info_enabled is True
    assert [record.getMessage() for record in collector.records] == [
        f"probe record of {logger.name}"
    ]
