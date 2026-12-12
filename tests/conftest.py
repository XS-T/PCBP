"""Test setup: every test runs against an isolated data folder and the strict fake Alpaca (no network)."""
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

_DATA = tempfile.mkdtemp(prefix="cptb-test-")
os.environ.update(DATA_SOURCE="alpaca", DATA_DIR=_DATA, ALPACA_PAPER_KEY="PKTEST", ALPACA_PAPER_SECRET="s",
                  ALPACA_LIVE_KEY="AKLIVE", ALPACA_LIVE_SECRET="l", ADMIN_USER="admin",
                  ADMIN_PASSWORD="test-password-123", INTERNAL_TOKEN="i" * 32, SECRET_KEY="k" * 32)

import mock_alpaca  # noqa: E402

MOCK = mock_alpaca.Alpaca(days=240, tier=1)
mock_alpaca.install(MOCK)

from app.db import init_db  # noqa: E402

init_db()


@pytest.fixture(scope="session")
def alpaca():
    return MOCK


@pytest.fixture
def settings_restore():
    """Put any settings a test changes back afterwards."""
    from app.db import get_settings, set_setting
    before = get_settings()
    yield
    for k, v in before.items():
        set_setting(k, v)
