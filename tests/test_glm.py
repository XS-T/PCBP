"""Tests: GLM assist client — parsing, clamping, graceful degradation."""

from __future__ import annotations

import json

import pytest

from pcbp.glm import GLMAdvice, GLMClient, _parse_advice


def test_no_key_means_unavailable():
    c = GLMClient(api_key="")
    assert c.available is False
    adv = c.ask_for_tuning_advice({"directional_accuracy": 0.5})
    assert adv.ok is False
    assert "no api key" in adv.error


def test_parse_valid_advice():
    raw = json.dumps(
        {
            "notes": "market trending",
            "regime": "trending",
            "suggested_lr_multiplier": 1.3,
            "suggested_l2": 0.0005,
            "suggested_confidence_threshold": 0.002,
        }
    )
    adv = _parse_advice(raw)
    assert adv.ok
    assert adv.regime == "trending"
    assert adv.suggested_lr_multiplier == pytest.approx(1.3)
    assert adv.suggested_l2 == pytest.approx(5e-4)
    assert adv.suggested_confidence_threshold == pytest.approx(2e-3)


def test_parse_clamps_out_of_range():
    raw = json.dumps({"suggested_lr_multiplier": 99.0, "suggested_l2": 5.0})
    adv = _parse_advice(raw)
    assert adv.ok
    assert adv.suggested_lr_multiplier == 2.0  # clamped
    assert adv.suggested_l2 == 0.1  # clamped


def test_parse_tolerates_code_fences():
    raw = "```json\n{\"regime\": \"quiet\", \"notes\": \"ok\"}\n```"
    adv = _parse_advice(raw)
    assert adv.ok
    assert adv.regime == "quiet"


def test_parse_garbage_fails_cleanly():
    adv = _parse_advice("the market looks bullish today!")
    assert not adv.ok
    assert adv.error


def test_invalid_regime_dropped():
    adv = _parse_advice('{"regime": "moon"}')
    assert adv.ok
    assert adv.regime == ""


def test_engine_applies_clamped_glm_advice(tmp_path):
    from pcbp.config import BotConfig
    from pcbp.engine import TradingEngine
    from pcbp.paper import PaperBroker

    cfg = BotConfig(symbols=["BTC/USD"], data_dir=str(tmp_path))
    engine = TradingEngine(cfg, PaperBroker())
    adv = GLMAdvice(
        ok=True,
        suggested_lr_multiplier=1.5,
        suggested_l2=1e-3,
        suggested_confidence_threshold=0.002,
        regime="volatile",
    )
    applied = engine.apply_glm_advice(adv)
    assert any("lr" in a for a in applied)
    assert cfg.confidence_threshold == pytest.approx(0.002)
    for m in engine.models.values():
        assert m.l2_reg == pytest.approx(1e-3)


def test_engine_ignores_failed_advice(tmp_path):
    from pcbp.config import BotConfig
    from pcbp.engine import TradingEngine
    from pcbp.paper import PaperBroker

    cfg = BotConfig(symbols=["BTC/USD"], data_dir=str(tmp_path))
    engine = TradingEngine(cfg, PaperBroker())
    before = cfg.confidence_threshold
    adv = GLMAdvice(ok=False, error="http 429")
    assert engine.apply_glm_advice(adv) == []
    assert cfg.confidence_threshold == before
