"""Tests: Alpaca client plumbing (mocked transport, no network)."""

from __future__ import annotations

import pytest

from pcbp.alpaca import AlpacaClient, AlpacaError, _to_epoch
from pcbp.config import BotConfig


def test_to_epoch_rfc3339():
    assert _to_epoch("2026-01-01T00:00:00Z") == pytest.approx(1767225600.0)
    assert _to_epoch("2026-01-01T05:00:00+05:00") == pytest.approx(1767225600.0)


def test_to_epoch_epoch_inputs():
    assert _to_epoch(1767225600) == pytest.approx(1767225600.0)
    assert _to_epoch(1767225600000) == pytest.approx(1767225600.0)  # ms
    assert _to_epoch(None) == 0.0
    assert _to_epoch("garbage") == 0.0


def _make_client(monkeypatch, key="k", secret="s"):
    monkeypatch.setenv("ALPACA_API_KEY_ID", key)
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", secret)
    cfg = BotConfig()
    return AlpacaClient(cfg, mode="paper")


def test_missing_credentials_rejected(monkeypatch):
    monkeypatch.delenv("ALPACA_API_KEY_ID", raising=False)
    monkeypatch.delenv("ALPACA_API_SECRET_KEY", raising=False)
    with pytest.raises(AlpacaError, match="missing Alpaca credentials"):
        AlpacaClient(BotConfig(), mode="paper")


def test_client_targets_paper_endpoint(monkeypatch):
    c = _make_client(monkeypatch)
    assert c.base.startswith("https://paper-api.alpaca.markets")


def test_get_bars_parses_v1beta3_payload(monkeypatch):
    c = _make_client(monkeypatch)
    payload = {
        "bars": {
            "BTC/USD": [
                {"t": "2026-01-01T00:00:00Z", "o": "100", "h": "101", "l": "99", "c": "100.5", "v": "12.5"},
                {"t": "2026-01-01T00:01:00Z", "o": "100.5", "h": "102", "l": "100", "c": "101.5", "v": "8"},
            ]
        }
    }
    monkeypatch.setattr(c, "_request", lambda *a, **kw: payload)
    bars = c.get_bars("BTC/USD", timeframe="1Min", limit=2)
    assert len(bars) == 2
    assert bars[0]["c"] == pytest.approx(100.5)
    assert bars[0]["t"] == pytest.approx(1767225600.0)
    assert bars[1]["v"] == pytest.approx(8.0)


def test_get_bars_tolerates_network_failure(monkeypatch):
    c = _make_client(monkeypatch)

    def boom(*a, **kw):
        raise AlpacaError("network error GET: nope")

    monkeypatch.setattr(c, "_request", boom)
    assert c.get_bars("BTC/USD") == []


def test_get_bars_ignores_malformed_rows(monkeypatch):
    c = _make_client(monkeypatch)
    payload = {"bars": {"BTCUSD": [{"t": "x", "c": None}, {"t": "2026-01-01T00:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}]}}
    monkeypatch.setattr(c, "_request", lambda *a, **kw: payload)
    bars = c.get_bars("BTC/USD")
    assert len(bars) == 1


def test_get_bars_asks_alpaca_for_the_pair_with_a_slash_and_a_recent_window(monkeypatch):
    """Alpaca's crypto data API returns nothing for "BTCUSD", and without a start time it answers from midnight
    UTC, so a 30-bar limit would return the same first half hour forever."""
    import time
    import urllib.parse

    c = _make_client(monkeypatch)
    seen = {}

    def fake(method, path, base=None):
        seen["path"], seen["base"] = path, base
        return {"bars": {"BTC/USD": []}}

    monkeypatch.setattr(c, "_request", fake)
    c.get_bars("BTC/USD", timeframe="1Min", limit=30)
    q = urllib.parse.parse_qs(urllib.parse.urlparse(seen["path"]).query)
    assert q["symbols"] == ["BTC/USD"] and "symbols=BTC%2FUSD" in seen["path"]
    start = time.mktime(time.strptime(q["start"][0], "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
    assert 25 * 60 <= time.time() - start <= 30 * 60, "the newest bars fit within the limit"
    assert seen["base"] == c.cfg.alpaca_data_url
    c.get_bars("ETHUSD", timeframe="1Hour", limit=10)
    assert "symbols=ETH%2FUSD" in seen["path"]


def test_get_bars_can_report_errors_to_the_loop(monkeypatch):
    c = _make_client(monkeypatch)

    def boom(*a, **kw):
        raise AlpacaError("HTTP 403 GET /v1beta3/crypto/us/bars: forbidden")

    monkeypatch.setattr(c, "_request", boom)
    assert c.get_bars("BTC/USD") == []
    with pytest.raises(AlpacaError, match="403"):
        c.get_bars("BTC/USD", raise_errors=True)
