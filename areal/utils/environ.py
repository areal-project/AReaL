# SPDX-License-Identifier: Apache-2.0

"""Typed, dynamically read environment settings for AReaL."""

import getpass
import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from logging import Logger
from types import EllipsisType
from typing import Any, Generic, NoReturn, TypeVar, cast

T = TypeVar("T")
_StrT = TypeVar("_StrT", str, str | None)
_IntT = TypeVar("_IntT", int, int | None)

_warned_bool_env_var_keys = set()
_warned_numeric_env_var_values = set()
_warned_rank_env_var_values = set()


@cache
def _logger() -> Logger:
    from areal.utils import logging

    return logging.getLogger("EnvironUtils")


def _lookup(
    name: str,
    fallback_names: tuple[str, ...],
    allow_empty: bool,
    environ: Mapping[str, str] | None,
) -> str | None:
    source = os.environ if environ is None else environ
    for candidate in (name, *fallback_names):
        value = source.get(candidate)
        if value is not None and (allow_empty or value.strip()):
            return value
    return None


def get_env_var(
    name: str,
    default: str | None = None,
    *,
    fallback_names: tuple[str, ...] = (),
    allow_empty: bool = False,
) -> str | None:
    """Read an environment variable with ordered fallback names.

    Empty values are skipped by default so a legacy name can supply the value.
    Set ``allow_empty=True`` when an explicitly empty value has domain meaning.
    """
    value = _lookup(name, fallback_names, allow_empty, None)
    return default if value is None else value


def get_bool_env_var(
    name: str,
    default: str = "false",
    *,
    fallback_names: tuple[str, ...] = (),
    truthy_values: tuple[str, ...] = ("true", "1"),
    falsy_values: tuple[str, ...] = ("false", "0"),
    strip_value: bool = False,
) -> bool:
    """Read a boolean environment variable.

    The default accepted values remain backward compatible. Callers that
    historically accepted additional spellings can opt in through
    ``truthy_values`` and ``falsy_values``.
    """
    value = get_env_var(
        name,
        default,
        fallback_names=fallback_names,
        # Preserve the original single-name behavior: an explicitly empty
        # boolean is invalid rather than silently replaced by the default.
        allow_empty=not fallback_names,
    )
    assert value is not None
    return _parse_bool(name, value, truthy_values, falsy_values, strip_value)


def _parse_bool(
    name: str,
    value: str,
    truthy_values: tuple[str, ...],
    falsy_values: tuple[str, ...],
    strip_value: bool,
    strict: bool = False,
    warn: bool = True,
) -> bool:
    value = (value.strip() if strip_value else value).lower()

    if (value not in truthy_values) and (value not in falsy_values):
        if strict:
            raise ValueError(f"Invalid {name} boolean value; use true or false")
        if not warn:
            return False
        if value not in _warned_bool_env_var_keys:
            _logger().warning(
                f"get_bool_env_var({name}) see non-understandable value={value} and treat as false"
            )
        _warned_bool_env_var_keys.add(value)

    return value in truthy_values


def get_float_env_var(name: str, default: float) -> float:
    return EnvFloat(default, name=name).get()


def get_int_env_var(name: str, default: int) -> int:
    return EnvInt(default, name=name).get()


def is_in_ci():
    return envs.AREAL_IS_IN_CI.get()


def is_single_controller():
    return not envs.AREAL_SPMD_MODE.get()


def rank_in_env_filter(name: str, rank: int) -> bool:
    """Return whether rank is selected by a comma/range env filter.

    Empty or unset values mean all ranks. Accepted examples: ``0``, ``0,2``,
    ``0-3``, and ``all``.
    """

    return _rank_matches(name, rank, os.getenv(name))


def _rank_matches(name: str, rank: int, value: str | None) -> bool:
    if value is None or value.strip() == "":
        return True

    value = value.strip().lower()
    if value == "all":
        return True

    selected: set[int] = set()
    for raw_part in value.split(","):
        part = raw_part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                start_raw, end_raw = part.split("-", 1)
                start = int(start_raw)
                end = int(end_raw)
                if end < start:
                    raise ValueError
                selected.update(range(start, end + 1))
            else:
                selected.add(int(part))
        except ValueError:
            warn_key = (name, value)
            if warn_key not in _warned_rank_env_var_values:
                _logger().warning(
                    "rank_in_env_filter(%s) got invalid value=%s and will ignore part=%s",
                    name,
                    value,
                    part,
                )
                _warned_rank_env_var_values.add(warn_key)

    return rank in selected


@dataclass
class EnvVar(Generic[T]):
    """A setting bound by attribute name. Only the primary key is written."""

    default: T | Callable[[], T]
    category: str = ""
    description: str = ""
    description_zh: str = ""
    name: str = ""
    default_display: str | None = None
    fallback_names: tuple[str, ...] = ()
    internal: bool = False
    allow_empty: bool = False
    strict: bool = False

    def __set_name__(self, owner: type, name: str) -> None:
        if not self.name:
            self.name = name

    def _raw(self, environ: Mapping[str, str] | None) -> str | None:
        return _lookup(self.name, self.fallback_names, self.allow_empty, environ)

    def is_set(self, *, environ: Mapping[str, str] | None = None) -> bool:
        return self._raw(environ) is not None

    def _parse(self, value: str) -> T:
        return cast(T, value)

    def get(
        self,
        default: T | EllipsisType = ...,
        *,
        environ: Mapping[str, str] | None = None,
    ) -> T:
        value = self._raw(environ)
        if value is not None:
            try:
                return self._parse(value)
            except ValueError:
                if self.strict:
                    raise
        if default is ...:
            default = self.default() if callable(self.default) else self.default
        if (
            value is not None
            and (self.name, value) not in _warned_numeric_env_var_values
        ):
            _logger().warning("Invalid %s=%r; using %s", self.name, value, default)
            _warned_numeric_env_var_values.add((self.name, value))
        return default

    def set(self, value: Any) -> None:
        os.environ[self.name] = str(int(value) if isinstance(value, bool) else value)

    def clear(self) -> None:
        os.environ.pop(self.name, None)

    @contextmanager
    def override(self, value: Any) -> Iterator[None]:
        """Temporarily replace or unset the primary key; aliases remain visible."""
        previous = os.environ.get(self.name)
        try:
            if value is None:
                self.clear()
            else:
                self.set(value)
            yield
        finally:
            if previous is None:
                self.clear()
            else:
                self.set(previous)

    def __bool__(self) -> NoReturn:
        target = f"envs.{self.name}" if self.name else type(self).__name__
        raise TypeError(f"Use `{target}.get()` instead of `{target}`")

    def __len__(self) -> NoReturn:
        target = f"envs.{self.name}" if self.name else type(self).__name__
        raise TypeError(f"Use `{target}.get()` instead of `len({target})`")


@dataclass
class EnvStr(EnvVar[_StrT]):
    strip_value: bool = False

    def _parse(self, value: str) -> str:
        return value.strip() if self.strip_value else value


@dataclass
class EnvBool(EnvVar[bool]):
    truthy_values: tuple[str, ...] = ("true", "1")
    falsy_values: tuple[str, ...] = ("false", "0")
    strip_value: bool = False
    warn: bool = True
    allow_empty: bool = True

    def _parse(self, value: str) -> bool:
        return _parse_bool(
            self.name,
            value,
            self.truthy_values,
            self.falsy_values,
            self.strip_value,
            self.strict,
            self.warn,
        )


class EnvInt(EnvVar[_IntT]):
    def _parse(self, value: str) -> int:
        return int(value)


class EnvFloat(EnvVar[float]):
    def _parse(self, value: str) -> float:
        return float(value)


class EnvRankFilter(EnvStr[str]):
    def matches(self, rank: int, *, environ: Mapping[str, str] | None = None) -> bool:
        return _rank_matches(self.name, rank, self.get(environ=environ))


def _dte_flag(alias: str, description: str, description_zh: str) -> EnvBool:
    return EnvBool(
        False,
        "DTE",
        description,
        description_zh,
        fallback_names=(alias,),
        truthy_values=("1", "true", "yes", "on"),
        falsy_values=("0", "false", "no", "off"),
        strip_value=True,
        allow_empty=False,
    )


class Envs:
    """AReaL settings in documentation order, grouped by subsystem."""

    AREAL_SPMD_MODE = EnvBool(
        False,
        "Runtime",
        "Run one trainer per rank instead of a single controller.",
        "每个 rank 运行一个训练进程，而非使用单控制器。",
        internal=True,
    )
    AREAL_IS_IN_CI = EnvBool(
        False, "Runtime", "Enable CI-specific behavior.", "启用持续集成环境下的行为。"
    )
    AREAL_HOME = EnvStr(
        None,
        "Runtime",
        "Root for CLI state and configuration.",
        "CLI 状态和配置的根目录。",
        default_display="~/.areal",
        allow_empty=True,
    )
    AREAL_CACHE_DIR = EnvStr(
        lambda: f"/tmp/areal-{getpass.getuser()}",
        "Runtime",
        "Root for launcher-managed kernel and server caches.",
        "启动器管理的内核和推理服务缓存根目录。",
        default_display="/tmp/areal-<user>",
        allow_empty=True,
    )
    AREAL_ADMIN_KEY = EnvStr(
        "areal-data-admin",
        "Runtime",
        "Data service administrator key.",
        "数据服务管理密钥。",
        allow_empty=True,
    )
    AREAL_ROUTER_ADMIN_API_KEY = EnvStr(
        "areal-admin-key",
        "Runtime",
        "API key for router administration.",
        "路由器管理接口密钥。",
        allow_empty=True,
    )
    AREAL_ALLOW_DEFAULT_ADMIN_KEY = EnvStr(
        "0",
        "Runtime",
        "Set exactly 1 to allow the default key on non-loopback interfaces. Use only on trusted networks.",
        "仅设为 1 时允许在非回环接口使用默认密钥。仅限可信网络。",
        allow_empty=True,
    )
    AREAL_RAY_ADDRESS = EnvStr(
        None,
        "Runtime",
        "Ray Dashboard URL for standalone CLI submissions.",
        "独立 CLI 提交任务时使用的 Ray Dashboard 地址。",
        default_display="http://127.0.0.1:8265",
        allow_empty=True,
    )
    AREAL_REMOTE_USER = EnvStr(
        None,
        "Runtime",
        "Remote username for standalone CLI submissions.",
        "独立 CLI 提交任务时使用的远端用户名。",
        default_display="<local username>",
        allow_empty=True,
    )

    AREAL_NODE_RANK = EnvStr(
        None,
        "Cluster",
        "Ray bootstrap node rank, checked before RANK and OMPI_COMM_WORLD_RANK.",
        "Ray 启动时优先于 RANK 和 OMPI_COMM_WORLD_RANK 的节点序号。",
        allow_empty=True,
    )
    AREAL_NODE_IP = EnvStr(
        None,
        "Cluster",
        "Override the Ray node IP before POD_IP or hostname detection.",
        "指定 Ray 节点 IP，优先于 POD_IP 和主机地址探测。",
        allow_empty=True,
    )
    AREAL_MASTER_ADDR = EnvStr(
        None,
        "Cluster",
        "Ray head address, preferred over MASTER_ADDR.",
        "Ray 头节点地址，优先于 MASTER_ADDR。",
        allow_empty=True,
    )
    AREAL_LLM_SERVER_ADDRS = EnvStr(
        None,
        "Cluster",
        "Comma-separated inference server addresses.",
        "用逗号分隔的推理服务地址。",
        allow_empty=True,
    )
    AREAL_SGLANG_MULTI_NODE_RANK = EnvInt(
        None,
        "Cluster",
        "Node rank within the SGLang instance.",
        "SGLang 实例内的节点序号。",
        internal=True,
        strict=True,
        allow_empty=True,
    )
    AREAL_SGLANG_MULTI_NODE_MASTER_ADDR = EnvStr(
        None,
        "Cluster",
        "SGLang rendezvous host.",
        "SGLang 多节点初始化主机。",
        internal=True,
        allow_empty=True,
    )
    AREAL_SGLANG_MULTI_NODE_MASTER_PORT = EnvInt(
        None,
        "Cluster",
        "SGLang rendezvous port.",
        "SGLang 多节点初始化端口。",
        internal=True,
        strict=True,
        allow_empty=True,
    )
    AREAL_VLLM_MULTI_NODE_RANK = EnvInt(
        None,
        "Cluster",
        "Node rank within the vLLM instance.",
        "vLLM 实例内的节点序号。",
        internal=True,
        strict=True,
        allow_empty=True,
    )
    AREAL_VLLM_MULTI_NODE_MASTER_ADDR = EnvStr(
        None,
        "Cluster",
        "vLLM rendezvous host.",
        "vLLM 多节点初始化主机。",
        internal=True,
        allow_empty=True,
    )
    AREAL_VLLM_MULTI_NODE_MASTER_PORT = EnvInt(
        None,
        "Cluster",
        "vLLM rendezvous port.",
        "vLLM 多节点初始化端口。",
        internal=True,
        strict=True,
        allow_empty=True,
    )
    AREAL_SGLANG_BASE_GPU_ID = EnvInt(
        None,
        "Cluster",
        "First logical GPU for colocated SGLang. Must be nonnegative and zero under device isolation.",
        "共置 SGLang 的起始逻辑 GPU 编号。必须非负，设备隔离时必须为零。",
        strict=True,
        allow_empty=True,
    )
    AREAL_SGLANG_FORK = EnvStr(
        "",
        "Cluster",
        "Select the Theta fork with theta.",
        "设为 theta 选择 Theta 分支。",
        allow_empty=True,
    )
    AREAL_SGLANG_DROP_LD_PRELOAD = EnvBool(
        False,
        "Cluster",
        "Drop LD_PRELOAD for SGLang on 1, true, yes, y or on. Enabled by default with AWEX.",
        "设为 1、true、yes、y 或 on 时移除 SGLang 的 LD_PRELOAD。使用 AWEX 时默认开启。",
        default_display="AWEX: 1 / otherwise: 0",
        truthy_values=("1", "true", "yes", "y", "on"),
        strip_value=True,
        warn=False,
    )
    AREAL_XPU_DEVICE_OFFSET = EnvInt(
        0,
        "Cluster",
        "Offset added to local rank to select the XPU.",
        "加到本地 rank 上以选择 XPU 的偏移量。",
        strict=True,
        allow_empty=True,
        internal=True,
    )

    AREAL_USE_WEFTMOE = EnvStr(
        "0",
        "Training",
        "Set exactly 1 to use WeftMoE in Megatron training and colocated SGLang rollout.",
        "仅设为 1 时在 Megatron 训练和共置 SGLang 采样中启用 WeftMoE。",
    )
    AREAL_FLEX_ATTENTION_BLOCK_SIZE = EnvInt(
        128,
        "Training",
        "FlexAttention block size for tree attention.",
        "树注意力使用的 FlexAttention 块大小。",
        strict=True,
        allow_empty=True,
    )
    AREAL_USE_TRITON_TREE_ATTN = EnvInt(
        0,
        "Training",
        "Enable experimental Triton tree attention when the integer equals 1.",
        "整数值等于 1 时启用实验性 Triton 树注意力。",
        strict=True,
        allow_empty=True,
    )
    AREAL_DISABLE_FLEX_ATTENTION_DYNAMIC = EnvStr(
        "0",
        "Training",
        "Set exactly 1 to disable dynamic FlexAttention compilation.",
        "仅设为 1 时禁用 FlexAttention 动态编译。",
        allow_empty=True,
    )
    AREAL_VLM_ALIGN_SGLANG = EnvBool(
        True,
        "Training",
        "Align image processing with SGLang. Accepts true/false, 1/0, yes/no and y/n; other values raise an error.",
        "图像处理与 SGLang 对齐。接受 true/false、1/0、yes/no 和 y/n；其他值报错。",
        truthy_values=("true", "1", "yes", "y"),
        falsy_values=("false", "0", "no", "n"),
        strict=True,
        strip_value=True,
    )
    AREAL_NODE_SHARED_VISION = EnvStr(
        "0",
        "Training",
        "Set exactly 1 to share vision inputs within a node.",
        "仅设为 1 时在节点内共享视觉输入。",
        allow_empty=True,
    )
    AREAL_VISION_SHM_DIR = EnvStr(
        "/dev/shm",
        "Training",
        "Directory for shared vision data.",
        "视觉数据共享目录。",
        allow_empty=True,
    )
    AREAL_AWEX_FORCE_SGLANG_METRICS = EnvStr(
        "1",
        "Training",
        "Only 1 forces SGLang metrics for AWEX.",
        "仅设为 1 时为 AWEX 强制开启 SGLang 指标。",
        allow_empty=True,
    )
    AREAL_AWEX_RESULT_IPC = EnvStr(
        None,
        "Training",
        "IPC path for scheduler results.",
        "调度器结果的 IPC 路径。",
        internal=True,
        allow_empty=True,
    )

    AREAL_PERF_TRACER_RANKS = EnvRankFilter(
        "all",
        "Diagnostics",
        "Ranks that emit performance traces.",
        "记录性能追踪的 rank。",
        allow_empty=True,
    )
    AREAL_MEMORY_PROFILER_RANKS = EnvRankFilter(
        "all",
        "Diagnostics",
        "Ranks that collect memory profiles.",
        "采集内存分析数据的 rank。",
        allow_empty=True,
    )
    AREAL_TORCH_PROFILER_PROFILE_MEMORY = EnvBool(
        True,
        "Diagnostics",
        "Record memory usage in the PyTorch profiler.",
        "在 PyTorch profiler 中记录内存使用情况。",
    )
    AREAL_PROXY_WARN_ONCE = EnvStr(
        "0",
        "Diagnostics",
        "Set exactly 1 to suppress repeated proxy warnings.",
        "仅设为 1 时抑制代理的重复告警。",
        allow_empty=True,
    )
    AREAL_OPENAI_CACHE_MISMATCH_DUMP_DIR = EnvStr(
        None,
        "Diagnostics",
        "Write mismatched cache messages here; unset or empty disables dumps.",
        "缓存消息不匹配时的转储目录；未设置或为空时禁用。",
        allow_empty=True,
    )
    AREAL_OPENAI_CACHE_MISMATCH_DUMP_LIMIT = EnvInt(
        20,
        "Diagnostics",
        "Maximum mismatch dumps; nonpositive means unlimited.",
        "不匹配转储次数上限；非正数表示不限。",
        strict=True,
        allow_empty=True,
    )
    AREAL_SESSION_ID = EnvStr(
        "subproc",
        "Diagnostics",
        "Proxy workflow subprocess session identifier.",
        "代理工作流子进程的会话标识。",
        internal=True,
        allow_empty=True,
    )
    AREAL_EXPORT_STYLE = EnvStr(
        None,
        "Diagnostics",
        "Proxy workflow subprocess export style.",
        "代理工作流子进程的导出方式。",
        internal=True,
        allow_empty=True,
    )

    AWEX_META_SERVER_ADDR = EnvStr(
        None,
        "AWEX",
        "AWEX metadata server address. An empty address skips plugin registration.",
        "AWEX 元数据服务地址，空地址跳过插件注册。",
        allow_empty=True,
    )
    AWEX_TRANSFER_RANK = EnvInt(
        None,
        "AWEX",
        "Explicit weight transfer rank.",
        "显式指定权重传输 rank。",
        strict=True,
        allow_empty=True,
        internal=True,
    )
    AWEX_TRANSFER_RANK_BASE = EnvInt(
        None,
        "AWEX",
        "First transfer rank assigned to the inference server.",
        "推理服务的起始传输 rank。",
        strict=True,
        allow_empty=True,
        internal=True,
    )
    AWEX_COLOCATE_TIMEOUT_S = EnvFloat(
        1800.0,
        "AWEX",
        "Colocated transfer timeout in seconds. Callers may supply a different default.",
        "共置传输超时秒数，调用方可指定其他默认值。",
    )
    AWEX_WU_USE_GROUP = EnvInt(
        1,
        "AWEX",
        "Use grouped weight updates for any nonzero integer.",
        "任意非零整数均启用分组权重更新。",
        strict=True,
        allow_empty=True,
    )
    AWEX_P2P_HCCL_BUFFER_SIZE = EnvInt(
        200,
        "AWEX",
        "HCCL buffer size for point-to-point transfers.",
        "点对点传输的 HCCL 缓冲区大小。",
        strict=True,
        allow_empty=True,
    )
    AWEX_PAUSED_POLL_INTERVAL_S = EnvFloat(
        0.01,
        "AWEX",
        "Polling interval in seconds while paused.",
        "暂停期间的轮询间隔（秒）。",
    )
    AWEX_WRITER_VERSION_POLL_TIMEOUT_S = EnvFloat(
        5.0,
        "AWEX",
        "Timeout in seconds for a writer version poll.",
        "单次写端版本轮询的超时时间（秒）。",
    )
    AWEX_WRITER_VERSION_LOG_INTERVAL_S = EnvFloat(
        60.0,
        "AWEX",
        "Seconds between logs while waiting for the writer version.",
        "等待写端版本时的日志间隔（秒）。",
    )
    AWEX_READER_MAX_RETRIES = EnvInt(
        1000,
        "AWEX",
        "Maximum reader retries during weight transfer.",
        "权重传输时读取端的最大重试次数。",
        strict=True,
        allow_empty=True,
    )

    DTE_SEPARATION_WEIGHT_UPDATE = _dte_flag(
        "AWEX_SEPARATION_WEIGHT_UPDATE",
        "Enable weight updates across separate training and inference devices.",
        "启用训练和推理分卡时的权重更新。",
    )
    DTE_DELTA_TRANSFER = _dte_flag(
        "AWEX_DELTA_TRANSFER",
        "Transfer sparse weight deltas with separated weight updates.",
        "分卡更新时传输稀疏权重增量。",
    )
    DTE_DELTA_ANCHOR_INTERVAL = EnvInt(
        0,
        "DTE",
        "Interval between full weight snapshots; zero disables periodic anchors.",
        "完整权重快照的间隔，零表示禁用周期性快照。",
        fallback_names=("AWEX_DELTA_ANCHOR_INTERVAL",),
        strict=True,
    )
    DTE_STREAMING_RECONSTRUCT = _dte_flag(
        "PYQ_STREAMING_RECONSTRUCT",
        "Reconstruct pre-step tensors lazily during HF conversion.",
        "在 HF 转换期间按需重建更新前的张量。",
    )
    DTE_DELTA_INVERSION_DEBUG = _dte_flag(
        "AWEX_DELTA_INVERSION_DEBUG", "Enable inversion diagnostics.", "启用反演诊断。"
    )
    DTE_INVERSION_ALLREDUCE_WINDOW_MB = EnvFloat(
        512.0,
        "DTE",
        "In-flight inversion all-reduce budget in MiB. Zero forces synchronous operation.",
        "反演时在途 all-reduce 的预算（MiB），零表示同步执行。",
        fallback_names=("AWEX_INVERSION_ALLREDUCE_WINDOW_MB",),
        strict=True,
    )
    DTE_INVERSION_COMPUTE_ON_CPU = _dte_flag(
        "AWEX_INVERSION_COMPUTE_ON_CPU",
        "Run AdamW inversion on the CPU instead of the payload device.",
        "在 CPU 而非载荷设备上执行 AdamW 反演。",
    )
    DTE_DELTA_INVERSION_BF16_MARGIN_REL = EnvFloat(
        1e-4,
        "DTE",
        "Relative margin for BF16 rounding boundaries.",
        "BF16 舍入边界的相对裕量。",
        fallback_names=("AWEX_DELTA_INVERSION_BF16_MARGIN_REL",),
        strict=True,
    )
    DTE_DELTA_INVERSION_DENSE_PARAM_SUFFIXES = EnvStr(
        ".mlp.gate.weight",
        "DTE",
        "Comma-separated parameter suffixes sent densely. An empty string disables the list.",
        "以稠密方式传输的参数后缀，用逗号分隔。空字符串禁用该列表。",
        fallback_names=("AWEX_DELTA_INVERSION_DENSE_PARAM_SUFFIXES",),
        allow_empty=True,
    )
    DTE_BOUNDARY_CHUNK_ELEMS = EnvInt(
        50_000_000,
        "DTE",
        "Elements per rounding-boundary check chunk. Nonpositive values disable chunking.",
        "每块舍入边界检查的元素数，非正数禁用分块。",
        fallback_names=("PYQ_BOUNDARY_CHUNK_ELEMS",),
        strict=True,
    )

    @classmethod
    def all_vars(cls) -> tuple[EnvVar[Any], ...]:
        return tuple(field for field in vars(cls).values() if isinstance(field, EnvVar))

    @classmethod
    def by_category(cls) -> dict[str, list[EnvVar[Any]]]:
        groups: dict[str, list[EnvVar[Any]]] = {}
        for field in cls.all_vars():
            groups.setdefault(field.category, []).append(field)
        return groups


envs = Envs()


def weftmoe_enabled(env: Mapping[str, str] | None = None) -> bool:
    return envs.AREAL_USE_WEFTMOE.get(environ=env) == "1"


def weftmoe_fp8_enabled(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    return weftmoe_enabled(source) and source.get("WEFTMOE_FP8") == "1"
