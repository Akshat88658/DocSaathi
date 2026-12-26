"""Offline enforcement utilities and telemetry disablement.

Two layers guarantee offline runtime behavior:
1. Environment variables (``HF_HUB_OFFLINE=1``, telemetry flags off) prevent
   Hugging Face, ChromaDB, and Streamlit from attempting remote downloads or
   analytics pings.
2. :func:`block_non_local_sockets` monkeypatches Python's ``socket`` layer
   during tests (and optional strict runs) so any non-localhost network call
   immediately raises :class:`OfflineViolationError`.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from rag.config import OfflineSettings

DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost", "::1")


class OfflineViolationError(RuntimeError):
    """Raised when runtime code attempts to connect to a non-localhost host."""


def apply_offline_env(settings: OfflineSettings) -> dict[str, str]:
    """Apply offline and telemetry-disabling environment variables.

    Returns the dictionary of variables applied so callers and tests can
    verify them explicitly.
    """
    applied: dict[str, str] = {
        "HF_HUB_OFFLINE": "1" if settings.hf_hub_offline else "0",
        "TRANSFORMERS_OFFLINE": "1" if settings.transformers_offline else "0",
        "HF_DATASETS_OFFLINE": "1" if settings.hf_datasets_offline else "0",
        "ANONYMIZED_TELEMETRY": "True" if settings.chroma_anonymized_telemetry else "False",
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": (
            "true" if settings.streamlit_gather_usage_stats else "false"
        ),
        "DO_NOT_TRACK": "1",
    }
    for key, value in applied.items():
        os.environ[key] = value
    return applied


def is_local_host(
    host: Any, allowed_hosts: tuple[str, ...] = DEFAULT_ALLOWED_HOSTS
) -> bool:
    """Return ``True`` if ``host`` refers to the local loopback interface."""
    if host is None:
        return False
    if isinstance(host, bytes):
        host_str = host.decode("ascii", errors="ignore").strip().lower()
    else:
        host_str = str(host).strip().lower()

    if not host_str:
        return False
    if host_str in {h.lower() for h in allowed_hosts}:
        return True

    bare_host = host_str.strip("[]")
    try:
        return ipaddress.ip_address(bare_host).is_loopback
    except ValueError:
        return False


def _extract_host(address: Any) -> Any:
    """Extract the host component from a socket address tuple."""
    if isinstance(address, tuple) and len(address) >= 1:
        return address[0]
    return None


@contextmanager
def block_non_local_sockets(
    allowed_hosts: tuple[str, ...] = DEFAULT_ALLOWED_HOSTS,
) -> Iterator[None]:
    """Context manager blocking all outbound connections except to localhost.

    Patches ``socket.socket.connect``, ``socket.socket.connect_ex``, and
    ``socket.create_connection``. Local Unix domain sockets (``AF_UNIX``) are
    allowed when present on the platform because they never leave the machine.
    """
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex
    original_create_connection = socket.create_connection
    af_unix = getattr(socket, "AF_UNIX", None)

    def _guard_address(sock: socket.socket, address: Any) -> None:
        if af_unix is not None and sock.family == af_unix:
            return
        host = _extract_host(address)
        if not is_local_host(host, allowed_hosts):
            raise OfflineViolationError(
                f"Blocked non-localhost socket connection to {host!r}"
            )

    def guarded_connect(self: socket.socket, address: Any) -> Any:
        _guard_address(self, address)
        return original_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> Any:
        _guard_address(self, address)
        return original_connect_ex(self, address)

    def guarded_create_connection(
        address: Any,
        *args: Any,
        **kwargs: Any,
    ) -> socket.socket:
        host = _extract_host(address)
        if not is_local_host(host, allowed_hosts):
            raise OfflineViolationError(
                f"Blocked non-localhost socket connection to {host!r}"
            )
        return original_create_connection(address, *args, **kwargs)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
    socket.create_connection = guarded_create_connection  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket.connect = original_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = original_connect_ex  # type: ignore[method-assign]
        socket.create_connection = original_create_connection  # type: ignore[assignment]
