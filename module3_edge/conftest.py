# conftest.py
# ─────────────────────────────────────────────────────────────
# Module 3 (edge) – pytest configuration.
# Puts module3_edge/ first on sys.path (its packages are all named
# edge_*, so nothing clashes with module1/module2) and appends the
# phase-1 modules.  The no_network fixture fails a test that opens a
# connection, as in module1_audio and module2_vision.
# ─────────────────────────────────────────────────────────────

import socket
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from edge_config.config import add_phase1_to_path  # noqa: E402

add_phase1_to_path()


@pytest.fixture()
def no_network(monkeypatch):
    """Fail the test if anything tries to open a network connection."""
    def _blocked(*args, **kwargs):
        raise AssertionError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
