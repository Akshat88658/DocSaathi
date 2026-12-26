"""Tests for offline environment flags and non-localhost socket blocking."""

from __future__ import annotations

import os
import socket
import unittest

from rag.config import load_config
from rag.offline import (
    OfflineViolationError,
    apply_offline_env,
    block_non_local_sockets,
    is_local_host,
)


class TestOfflineGuardrails(unittest.TestCase):
    """Ensure offline env vars are set and remote sockets are blocked."""

    def test_apply_offline_env(self) -> None:
        config = load_config()
        applied = apply_offline_env(config.offline)
        self.assertEqual(applied["HF_HUB_OFFLINE"], "1")
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
        self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(os.environ["ANONYMIZED_TELEMETRY"], "False")
        self.assertEqual(os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"], "false")

    def test_is_local_host(self) -> None:
        self.assertTrue(is_local_host("127.0.0.1"))
        self.assertTrue(is_local_host("localhost"))
        self.assertTrue(is_local_host("::1"))
        self.assertTrue(is_local_host("127.0.0.2"))
        self.assertFalse(is_local_host("example.com"))
        self.assertFalse(is_local_host("8.8.8.8"))
        self.assertFalse(is_local_host(None))
        self.assertFalse(is_local_host(""))

    def test_blocks_non_local_connect(self) -> None:
        with block_non_local_sockets():
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                with self.assertRaises(OfflineViolationError):
                    sock.connect(("93.184.216.34", 80))
            finally:
                sock.close()

    def test_blocks_non_local_connect_ex(self) -> None:
        with block_non_local_sockets():
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                with self.assertRaises(OfflineViolationError):
                    sock.connect_ex(("example.com", 443))
            finally:
                sock.close()

    def test_blocks_non_local_create_connection(self) -> None:
        with block_non_local_sockets():
            with self.assertRaises(OfflineViolationError):
                socket.create_connection(("example.com", 443), timeout=1)

    def test_allows_localhost_loopback_connection(self) -> None:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        try:
            with block_non_local_sockets():
                client = socket.create_connection(("127.0.0.1", port), timeout=2)
                conn, _ = server.accept()
                client.sendall(b"ping")
                received = conn.recv(4)
                client.close()
                conn.close()
            self.assertEqual(received, b"ping")
        finally:
            server.close()

    def test_restores_socket_functions_after_exit(self) -> None:
        original_connect = socket.socket.connect
        original_create_connection = socket.create_connection
        with block_non_local_sockets():
            self.assertIsNot(socket.create_connection, original_create_connection)
        self.assertIs(socket.socket.connect, original_connect)
        self.assertIs(socket.create_connection, original_create_connection)


if __name__ == "__main__":
    unittest.main()
