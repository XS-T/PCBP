"""Unit tests: config safety interlocks."""

from __future__ import annotations

import os

import pytest

from pcbp.config import LIVE_ACK_MARKER, BotConfig, TradingMode, TradingModeError


def test_default_mode_is_paper():
    cfg = BotConfig()
    assert cfg.trading_mode == TradingMode.PAPER
    assert cfg.resolved_mode == TradingMode.PAPER


def test_live_requires_all_interlocks(tmp_path, monkeypatch):
    cfg = BotConfig(trading_mode=TradingMode.LIVE, data_dir=str(tmp_path))

    # nothing set -> not satisfied
    ok, missing = cfg.live_interlocks_satisfied(cli_ack=False)
    assert not ok
    assert len(missing) >= 2

    # env only -> still missing CLI + ack file
    monkeypatch.setenv("PCBP_ALLOW_LIVE", "yes")
    ok, missing = cfg.live_interlocks_satisfied(cli_ack=True)
    assert not ok
    assert any("LIVE_RISK_ACKNOWLEDGED" in m for m in missing)

    # all four -> satisfied
    ack = tmp_path / "LIVE_RISK_ACKNOWLEDGED"
    ack.write_text(LIVE_ACK_MARKER, encoding="utf-8")
    ok, missing = cfg.live_interlocks_satisfied(cli_ack=True)
    assert ok, missing

    # require_mode resolves live
    assert cfg.require_mode(cli_ack=True) == TradingMode.LIVE


def test_live_without_ack_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("PCBP_ALLOW_LIVE", "yes")
    cfg = BotConfig(trading_mode=TradingMode.LIVE, data_dir=str(tmp_path))
    with pytest.raises(TradingModeError):
        cfg.require_mode(cli_ack=True)


def test_paper_mode_never_raises_even_with_env(tmp_path, monkeypatch):
    monkeypatch.setenv("PCBP_ALLOW_LIVE", "yes")
    cfg = BotConfig(data_dir=str(tmp_path))  # paper default
    assert cfg.require_mode(cli_ack=True) == TradingMode.PAPER


def test_config_load_yaml(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text(
        "trading_mode: paper\nsymbols: ['BTC/USD']\nglm:\n  enabled: true\n  model: glm-5.3\n",
        encoding="utf-8",
    )
    cfg = BotConfig.load(str(p))
    assert cfg.symbols == ["BTC/USD"]
    assert cfg.glm.enabled is True
    assert cfg.glm.model == "glm-5.3"


def test_alpaca_urls_by_mode():
    cfg = BotConfig()
    assert cfg.alpaca_base_url("paper").startswith("https://paper-api")
    assert cfg.alpaca_base_url("live").startswith("https://api.alpaca.markets")
