# SPDX-License-Identifier: Apache-2.0

"""Data operators, local execution, and content-addressed dataset snapshots."""

from .artifacts import materialize_tree, store_tree, verify_artifact
from .config import DataPipelineConfig, ExecutorConfig, OperatorStepConfig, StoreConfig
from .contracts import (
    ArtifactManifest,
    ArtifactRef,
    BlobDescriptor,
    DataRecord,
    ExecutionStats,
    JsonObject,
    ProductionReceipt,
    canonical_json_bytes,
    sha256_digest,
)
from .executor import (
    BusinessFailure,
    Executor,
    ItemOutcome,
    LocalExecutor,
    TransientInfraError,
)
from .operator import (
    DataOperator,
    OperatorContext,
    OperatorRegistry,
    OperatorResult,
    Pipeline,
    PipelineResult,
)
from .operators import (
    CalibrateOperator,
    DedupExcludeOperator,
    ExportOperator,
    ExternalToolOperator,
    FilterSelectOperator,
    IngestOperator,
    MapOperator,
    default_registry,
)
from .snapshot import DatasetSnapshot, export_hf_dataset, load_snapshot
from .store import (
    BlobStore,
    LocalBlobStore,
    MetadataStore,
    RequestCache,
    SQLiteMetadataStore,
)

__all__ = [
    "ArtifactManifest",
    "ArtifactRef",
    "BlobDescriptor",
    "BlobStore",
    "BusinessFailure",
    "CalibrateOperator",
    "DataOperator",
    "DataPipelineConfig",
    "DataRecord",
    "DatasetSnapshot",
    "DedupExcludeOperator",
    "ExecutionStats",
    "Executor",
    "ExecutorConfig",
    "ExportOperator",
    "ExternalToolOperator",
    "FilterSelectOperator",
    "IngestOperator",
    "ItemOutcome",
    "JsonObject",
    "LocalBlobStore",
    "LocalExecutor",
    "MapOperator",
    "MetadataStore",
    "OperatorContext",
    "OperatorRegistry",
    "OperatorResult",
    "OperatorStepConfig",
    "Pipeline",
    "PipelineResult",
    "ProductionReceipt",
    "RequestCache",
    "SQLiteMetadataStore",
    "StoreConfig",
    "TransientInfraError",
    "canonical_json_bytes",
    "default_registry",
    "export_hf_dataset",
    "load_snapshot",
    "materialize_tree",
    "sha256_digest",
    "store_tree",
    "verify_artifact",
]
