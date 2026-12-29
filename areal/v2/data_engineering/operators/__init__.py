# SPDX-License-Identifier: Apache-2.0
"""Built-in declarative operators."""

from ..operator import OperatorRegistry
from .calibrate import CalibrateOperator
from .dedup_exclude import DedupExcludeOperator
from .export import ExportOperator, HarborLayout, HarborSlotSource
from .external_tool import ExternalToolOperator, OutputContract
from .filter_select import FilterSelectOperator
from .group_by import GroupByOperator
from .ingest import IngestOperator, atif_steps_to_messages
from .join_op import JoinOperator
from .map import MapOperator
from .pack_sft import PackSFTOperator


def default_registry() -> OperatorRegistry:
    registry = OperatorRegistry()
    registry.register("ingest", IngestOperator)
    registry.register("dedup_exclude", DedupExcludeOperator)
    registry.register("calibrate", CalibrateOperator)
    registry.register("filter_select", FilterSelectOperator)
    registry.register("group_by", GroupByOperator)
    registry.register("join", JoinOperator)
    registry.register("map", MapOperator)
    registry.register("pack_sft", PackSFTOperator)
    registry.register("external_tool", ExternalToolOperator)
    registry.register("export", ExportOperator)
    return registry


__all__ = [
    "IngestOperator",
    "CalibrateOperator",
    "DedupExcludeOperator",
    "ExternalToolOperator",
    "OutputContract",
    "FilterSelectOperator",
    "GroupByOperator",
    "JoinOperator",
    "MapOperator",
    "PackSFTOperator",
    "ExportOperator",
    "HarborLayout",
    "HarborSlotSource",
    "atif_steps_to_messages",
    "default_registry",
]
