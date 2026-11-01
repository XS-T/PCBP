"""Regression tests: bar_interval normalisation (config + engine horizon).

A user config of ``bar_interval: 60`` (YAML int, seconds) used to crash
``TradingEngine._horizon_seconds`` with AttributeError and silently send
``timeframe=60`` to Alpaca. Both paths must now be safe for any user input.
"""

from __future__ import annotations

import pytest

from pcbp.config import BAR_INTERVALS, BotConfig, normalize_bar_interval
from pcbp.engine import TradingEngine
from pcbp.paper import PaperBroker


# --- pure normalisation ------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # canonical
        ("1Min", "1Min"),
        ("5Min", "5Min"),
        ("15Min", "15Min"),
        ("1Hour", "1Hour"),
        ("1Day", "1Day"),
        # case-insensitive + short aliases
        ("15min", "15Min"),
        ("1h", "1Hour"),
        ("5m", "5Min"),
        ("HOUR", "1Hour"),
        ("day", "1Day"),
        # numeric seconds (the YAML-int footgun)
        (60, "1Min"),
        (300, "5Min"),
        (900, "15Min"),
        (3600, "1Hour"),
        (86400, "1Day"),
        ("900", "15Min"),
        ("3600s", "1Hour"),
        # in-between values snap down to the largest bucket <= value
        (200, "1Min"),
        (400, "5Min"),
        (7200, "1Hour"),
        # garbage / degenerate -> safest smallest bucket
        ("banana", "1Min"),
        ("", "1Min"),
        (0, "1Min"),
        (-60, "1Min"),
        (None, "1Min"),
    ],
)
def test_normalize_bar_interval(raw, expected):
    assert normalize_bar_interval(raw) == expected


def test_bar_intervals_table_covers_all_canonical_names():
    assert set(BAR_INTERVALS) == {"1Min", "5Min", "15Min", "1Hour", "1Day"}


# --- config load path ---------------------------------------------------
def test_config_load_normalizes_yaml_int_interval(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "symbols: [BTC/USD]\nbar_interval: 60\ndata_dir: {}\n".format(tmp_path / "data"),
        encoding="utf-8",
    )
    cfg = BotConfig.load(cfg_file)
    assert cfg.bar_interval == "1Min"


def test_config_load_normalizes_alias_interval(tmp_path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "symbols: [BTC/USD]\nbar_interval: 1h\ndata_dir: {}\n".format(tmp_path / "data"),
        encoding="utf-8",
    )
    cfg = BotConfig.load(cfg_file)
    assert cfg.bar_interval == "1Hour"


def test_config_load_default_interval_unchanged():
    cfg = BotConfig.load(None)
    assert cfg.bar_interval == "1Min"


# --- engine horizon (the original crash site) ---------------------------
@pytest.mark.parametrize("interval", ["1Min", "5Min", "15Min", "1Hour", "1Day"])
def test_engine_horizon_seconds_all_canonical(tmp_path, interval):
    cfg = BotConfig(symbols=["BTC/USD"], bar_interval=interval, data_dir=str(tmp_path))
    eng = TradingEngine(cfg, PaperBroker())
    assert eng._horizon_seconds() == BAR_INTERVALS[interval]


def test_engine_survives_yaml_int_interval_end_to_end(tmp_path):
    """The exact crash: int bar_interval must not raise anywhere in on_bar."""
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "symbols: [BTC/USD]\nbar_interval: 60\ndata_dir: {}\n".format(tmp_path / "data"),
        encoding="utf-8",
    )
    cfg = BotConfig.load(cfg_file)
    eng = TradingEngine(cfg, PaperBroker())
    from pcbp.features import Bar

    before = eng.stats.iterations
    eng.on_bar("BTC/USD", Bar(ts=1_000.0, open=100.0, high=101.0, low=99.0, close=100.5, volume=10.0))
    eng.on_bar("BTC/USD", Bar(ts=1_060.0, open=100.5, high=101.5, low=100.0, close=101.0, volume=8.0))
    assert eng.stats.iterations == before + 2


def test_engine_survives_uncanonical_string_interval(tmp_path):
    cfg = BotConfig(symbols=["BTC/USD"], bar_interval="15min", data_dir=str(tmp_path))
    eng = TradingEngine(cfg, PaperBroker())
    assert eng._horizon_seconds() == 900.0
