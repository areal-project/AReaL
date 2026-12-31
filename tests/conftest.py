import socket

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Auto-mark backend-specific test files with `sglang` or `vllm`.

    Ensures single-backend tests (e.g. `test_sglang_*.py` or `test_vllm_*.py`)
    are automatically excluded when CI runs with `-m "... and not sglang"` or
    `-m "... and not vllm"`, even if a file omits an explicit `pytestmark`.
    """
    for item in items:
        filename = item.path.name.lower()
        has_sglang = "sglang" in filename
        has_vllm = "vllm" in filename
        if has_sglang == has_vllm:
            continue
        if has_sglang and item.get_closest_marker("vllm") is None:
            if item.get_closest_marker("sglang") is None:
                item.add_marker(pytest.mark.sglang)
        elif has_vllm and item.get_closest_marker("sglang") is None:
            if item.get_closest_marker("vllm") is None:
                item.add_marker(pytest.mark.vllm)


def _can_bind_ipv4_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
        return True
    except OSError:
        return False


def _can_bind_ipv6_loopback() -> bool:
    if not socket.has_ipv6:
        return False
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
        return True
    except OSError:
        return False


def _has_ipv4_route() -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
        return bool(ip) and not ip.startswith("127.")
    except OSError:
        return False


def _has_ipv6_route() -> bool:
    if not socket.has_ipv6:
        return False
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_DGRAM) as s:
            s.connect(("2001:4860:4860::8888", 80))
            ip = s.getsockname()[0]
        return bool(ip) and ip != "::1"
    except OSError:
        return False


@pytest.fixture(scope="session")
def ip_stack() -> dict[str, bool]:
    ipv4_loopback = _can_bind_ipv4_loopback()
    ipv6_loopback = _can_bind_ipv6_loopback()
    ipv4_route = _has_ipv4_route()
    ipv6_route = _has_ipv6_route()
    return {
        "ipv4_loopback": ipv4_loopback,
        "ipv6_loopback": ipv6_loopback,
        "ipv4_route": ipv4_route,
        "ipv6_route": ipv6_route,
    }
