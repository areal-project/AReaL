# SPDX-License-Identifier: Apache-2.0

"""Sandbox backends for code execution in rollouts and user scripts.

Currently provides Daytona as a cloud sandbox, using the Daytona v2 API
(``daytona>=2.20,<3``). Install via::

    uv sync --extra sandbox
"""

from ._client import DaytonaClientManager
from .runner import DaytonaRunner, DaytonaRunResult

__all__ = ["DaytonaClientManager", "DaytonaRunResult", "DaytonaRunner"]
