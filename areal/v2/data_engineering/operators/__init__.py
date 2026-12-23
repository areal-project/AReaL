# SPDX-License-Identifier: Apache-2.0
"""Built-in declarative operators."""

from ..operator import OperatorRegistry
from .calibrate import CalibrateOperator
from .dedup_exclude import DedupExcludeOperator
from .export import ExportOperator
from .external_tool import ExternalToolOperator
from .filter_select import FilterSelectOperator
from .ingest import IngestOperator
from .map import MapOperator


def default_registry() -> OperatorRegistry:
    registry = OperatorRegistry()
    registry.register("ingest", IngestOperator)
    registry.register("dedup_exclude", DedupExcludeOperator)
    registry.register("calibrate", CalibrateOperator)
    registry.register("filter_select", FilterSelectOperator)
    registry.register("map", MapOperator)
    registry.register("external_tool", ExternalToolOperator)
    registry.register("export", ExportOperator)
    return registry


__all__ = [
    "IngestOperator",
    "CalibrateOperator",
    "DedupExcludeOperator",
    "ExternalToolOperator",
    "FilterSelectOperator",
    "MapOperator",
    "ExportOperator",
    "default_registry",
]
