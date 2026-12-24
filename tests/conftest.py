import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest  # noqa: E402

from core import live_gate  # noqa: E402


@pytest.fixture(autouse=True)
def open_live_gate(monkeypatch):
    """The gate needs its tables. It is tested in tests/unit/test_g_guard_*."""
    monkeypatch.setattr(live_gate, "_cache", live_gate.Snapshot(
        {"require_edge_evidence": "false", "max_guard_age_minutes": "0"}, {}, None,
        read_at=float("inf")))
