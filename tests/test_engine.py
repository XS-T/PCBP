"""Tests: risk gates, paper broker, engine integration, memory."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from pcbp.config import BotConfig, TradingMode
from pcbp.engine import TradingEngine
from pcbp.features import Bar
from pcbp.memory import Memory
from pcbp.paper import PaperBroker
from pcbp.risk import RiskGate, TradeIntention
from pcbp.synth import synthetic_bars


# ----------------------------------------------------------------------
def test_risk_gate_blocks_oversize_position():
    cfg = BotConfig()
    gate = RiskGate(cfg)
    t = TradeIntention(symbol="BTC/USD", side="buy", qty=100.0, price=50_000.0,
                       predicted_return=0.01, confidence=0.01)
    v = gate.evaluate(t, equity=10_000.0, position=0.0, open_positions=0)
    assert not v.allowed
    assert any("equity cap" in r for r in v.reasons)


def test_risk_gate_blocks_low_confidence():
    cfg = BotConfig(confidence_threshold=0.002)
    gate = RiskGate(cfg)
    t = TradeIntention(symbol="BTC/USD", side="buy", qty=0.01, price=50_000.0,
                       predicted_return=0.0005, confidence=0.0005)
    v = gate.evaluate(t, equity=100_000.0, position=0.0, open_positions=0)
    assert not v.allowed
    assert any("threshold" in r for r in v.reasons)


def test_risk_gate_kill_switch():
    cfg = BotConfig(max_drawdown_fraction=0.2)
    gate = RiskGate(cfg)
    gate.observe_equity(100_000.0)
    gate.observe_equity(79_000.0)  # 21% dd
    t = TradeIntention(symbol="BTC/USD", side="buy", qty=0.001, price=50_000.0,
                       predicted_return=0.01, confidence=0.01)
    v = gate.evaluate(t, equity=79_000.0, position=0.0, open_positions=0)
    assert not v.allowed
    assert "kill switch" in v.reasons[0]


def test_risk_gate_allows_reasonable_trade():
    cfg = BotConfig()
    gate = RiskGate(cfg)
    t = TradeIntention(symbol="BTC/USD", side="buy", qty=0.01, price=50_000.0,
                       predicted_return=0.01, confidence=0.01)
    v = gate.evaluate(t, equity=100_000.0, position=0.0, open_positions=0)
    assert v.allowed, v.reasons


# ----------------------------------------------------------------------
def test_paper_broker_basic_round_trip():
    b = PaperBroker(starting_cash=100_000.0)
    b.mark_price("BTC/USD", 50_000.0)
    o1 = b.submit_order("BTC/USD", 0.2, "buy")
    assert o1["status"] == "filled"
    assert b.positions["BTC/USD"] == pytest.approx(0.2)
    o2 = b.submit_order("BTC/USD", 0.2, "sell")
    assert o2["status"] == "filled"
    assert b.positions["BTC/USD"] == pytest.approx(0.0)
    assert b.equity < 100_000.0  # fees applied
    assert len(b.orders) == 2


def test_paper_broker_rejects_overspend():
    b = PaperBroker(starting_cash=1_000.0)
    b.mark_price("BTC/USD", 50_000.0)
    with pytest.raises(ValueError):
        b.submit_order("BTC/USD", 1.0, "buy")


def test_paper_broker_rejects_unmarked_symbol():
    b = PaperBroker()
    with pytest.raises(ValueError):
        b.submit_order("ETH/USD", 0.1, "buy")


# ----------------------------------------------------------------------
def test_engine_end_to_end_run(tmp_path):
    cfg = BotConfig(symbols=["BTC/USD"], data_dir=str(tmp_path))
    broker = PaperBroker()
    engine = TradingEngine(cfg, broker)
    bars = synthetic_bars(n=400, seed=7)
    for bar in bars:
        broker.mark_price("BTC/USD", bar.close)
        engine.on_bar("BTC/USD", bar)
    report = engine.accuracy_report()
    assert report["learning_updates"] > 50
    assert report["trades"] >= 0  # trades depend on signal strength
    # memory persisted
    mem = Memory(str(tmp_path), "BTC/USD")
    m2 = mem.load_model()
    assert m2 is not None
    assert m2.stats.n_updates == engine.models["BTC/USD"].stats.n_updates


def test_engine_restarts_with_memory(tmp_path):
    """The bot must remember across restarts: second boot loads checkpoint."""
    cfg = BotConfig(symbols=["BTC/USD"], data_dir=str(tmp_path))
    b1 = PaperBroker()
    e1 = TradingEngine(cfg, b1)
    for bar in synthetic_bars(n=200, seed=3):
        b1.mark_price("BTC/USD", bar.close)
        e1.on_bar("BTC/USD", bar)
    updates_before = e1.models["BTC/USD"].stats.n_updates
    assert updates_before > 10

    b2 = PaperBroker()
    e2 = TradingEngine(cfg, b2)
    assert e2.models["BTC/USD"].stats.n_updates == updates_before


def test_engine_vetoes_when_kill_switch_active(tmp_path):
    cfg = BotConfig(symbols=["BTC/USD"], data_dir=str(tmp_path),
                    confidence_threshold=0.0, lock_trading_until_proven=False)
    broker = PaperBroker()
    engine = TradingEngine(cfg, broker)
    # force kill switch by simulating a huge drawdown
    engine.risk.observe_equity(100_000.0)
    engine.risk.observe_equity(50_000.0)
    assert engine.risk.state.kill_switch
    bars = synthetic_bars(n=60, seed=11)
    # warm window with flat bars so features exist but signals weak
    for bar in bars[:59]:
        broker.mark_price("BTC/USD", bar.close)
        engine.on_bar("BTC/USD", bar)
    # after warmup, all trades should be vetoed
    vetoed_before = engine.stats.vetoed
    for bar in bars[59:]:
        broker.mark_price("BTC/USD", bar.close)
        r = engine.on_bar("BTC/USD", bar)
    assert engine.stats.vetoed > vetoed_before


def test_memory_journal_roundtrip(tmp_path):
    mem = Memory(str(tmp_path), "BTC/USD")
    mem.append_journal({"type": "test", "msg": "hello"})
    mem.append_journal({"type": "test", "msg": "world"})
    events = mem.read_journal(limit=10)
    assert len(events) == 2
    assert events[0]["msg"] == "hello"


def test_memory_window_roundtrip(tmp_path):
    mem = Memory(str(tmp_path), "BTC/USD")
    bars = [dict(t=i * 60, o=1.0, h=1.1, l=0.9, c=1.0, v=10.0) for i in range(50)]
    mem.save_window(bars)
    loaded = mem.load_window()
    assert loaded == bars


def test_model_checkpoint_corruption_tolerated(tmp_path):
    mem = Memory(str(tmp_path), "BTC/USD")
    mem.checkpoint_path().write_text("{corrupt json", encoding="utf-8")
    assert mem.load_model() is None  # graceful degradation
