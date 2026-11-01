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
