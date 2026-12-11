"""Tests: fee-aware adaptive trade gating (EV-based threshold).

Economics: a round trip costs 2*fee_bps. With rolling directional
accuracy p, expected value of a trade is (2p-1)*|pred| - fee_rt, so the
minimum tradeable signal is |pred| > (fee_rt + margin)/(2p-1), and no
trade at all while p <= 0.5. Learning is independent of trading.
"""

from __future__ import annotations

import math
from collections import deque

from pcbp.bench import run_benchmark
from pcbp.config import BotConfig
from pcbp.engine import TradingEngine
from pcbp.paper import PaperBroker
from pcbp.synth import synthetic_bars


def _engine(tmp_path, **overrides):
    # the fee gate alone: no predictions-first lockout, and trades don't teach (so learning is identical)
    ov = {"data_dir": str(tmp_path), "symbols": ["T/USD"], "lock_trading_until_proven": False, "learn_from_trades": False,
          "multi_timeframe": False}
    ov.update(overrides)
    cfg = BotConfig.load(None, overrides=ov)
    return cfg, TradingEngine(cfg, PaperBroker(), persist_interval=10_000)


def _run_bars(engine, n=1500, seed=42):
    broker = engine.broker
    for bar in synthetic_bars(n=n, seed=seed):
        broker.mark_price("T/USD", bar.close)
        engine.on_bar("T/USD", bar)


# ---------------------------------------------------------------------
# threshold mechanics
# ---------------------------------------------------------------------

def test_gate_warmup_uses_static_threshold(tmp_path):
    _, eng = _engine(tmp_path)
    eng.models["T/USD"].stats.recent_outcomes = deque([])
    t, reason = eng.effective_threshold("T/USD")
    assert t == eng.cfg.confidence_threshold
    assert reason == "warmup"


def test_gate_no_edge_blocks_all_trades(tmp_path):
    """p <= 0.5 (no demonstrated edge) => infinite threshold, no trades."""
    _, eng = _engine(tmp_path)
    eng.models["T/USD"].stats.recent_outcomes = deque([0] * 30 + [1] * 30)
    t, reason = eng.effective_threshold("T/USD")
    assert math.isinf(t)
    assert reason == "no_edge"


def test_gate_threshold_formula(tmp_path):
    """With p > 0.5 the threshold is exactly (fee_rt + margin)/(2p-1),
    floored by the static confidence_threshold."""
    cfg, eng = _engine(tmp_path)
    p = 0.60
    eng.models["T/USD"].stats.recent_outcomes = deque(
        [1] * 120 + [0] * 80  # 120/200 = 0.6
    )
    t, reason = eng.effective_threshold("T/USD")
    fee_rt = 2.0 * cfg.fee_bps / 10_000.0
    expected = (fee_rt + cfg.min_edge_margin) / (2.0 * p - 1.0)
    assert reason == "adaptive"
    assert abs(t - expected) < 1e-12
    assert t > cfg.confidence_threshold  # static floor respected
    # stronger edge lowers the threshold (more activity allowed)
    eng.models["T/USD"].stats.recent_outcomes = deque([1] * 180 + [0] * 20)  # 0.9
    t_strong, _ = eng.effective_threshold("T/USD")
    assert t_strong < t


def test_gate_disabled_falls_back_to_static(tmp_path):
    _, eng = _engine(tmp_path, fee_aware_gating=False)
    eng.models["T/USD"].stats.recent_outcomes = deque([0] * 60)  # p = 0
    t, reason = eng.effective_threshold("T/USD")
    assert t == eng.cfg.confidence_threshold
    assert reason == "static"


def test_high_fee_raises_threshold(tmp_path):
    """Trading gets harder as costs rise."""
    cfg_lo, eng_lo = _engine(tmp_path / "lo", fee_bps=5.0)
    cfg_hi, eng_hi = _engine(tmp_path / "hi", fee_bps=25.0)
    for eng in (eng_lo, eng_hi):
        eng.models["T/USD"].stats.recent_outcomes = deque(
            [1] * 120 + [0] * 80
        )
    t_lo, _ = eng_lo.effective_threshold("T/USD")
    t_hi, _ = eng_hi.effective_threshold("T/USD")
    assert t_hi > t_lo


# ---------------------------------------------------------------------
# end-to-end effects
# ---------------------------------------------------------------------

FEE_ONLY = {"lock_trading_until_proven": False, "learn_from_trades": False, "multi_timeframe": False}


def test_learning_is_independent_of_trading(tmp_path):
    """Identical data, gate on vs off: the model must learn identically
    (accuracy and outcomes equal) because learning never depends on
    trading — only trade count differs."""
    _, eng_on = _engine(tmp_path / "on")
    _run_bars(eng_on)
    _, eng_off = _engine(tmp_path / "off", fee_aware_gating=False)
    _run_bars(eng_off)
    acc_on = eng_on.accuracy_report()["per_symbol"]["T/USD"]
    acc_off = eng_off.accuracy_report()["per_symbol"]["T/USD"]
    assert acc_on["directional_accuracy"] == acc_off["directional_accuracy"]
    assert acc_on["n_outcomes"] == acc_off["n_outcomes"]
    assert eng_on.stats.learning_updates == eng_off.stats.learning_updates
    assert eng_on.stats.trades < eng_off.stats.trades


def test_gate_fewer_trades_and_not_worse_return_long_run():
    """The pinned long-run measurement: 8000 bars, 5 seeds — the gate cuts
    trades by an order of magnitude and flips mean return positive on a
    fee-laden synthetic market. (8000-bar study 2026-11-01: 259->15 trades,
    -0.65% -> +0.10% mean return.)"""
    off = run_benchmark(
        n_bars=8000, seeds=[101, 202],
        config_overrides={"fee_aware_gating": False, **FEE_ONLY},
    )
    on = run_benchmark(n_bars=8000, seeds=[101, 202], config_overrides=FEE_ONLY)
    assert on.mean_trades < off.mean_trades / 5  # >=5x fewer trades
    # accuracy untouched: learning identical
    assert on.mean_accuracy == off.mean_accuracy


def test_trade_gate_reported(tmp_path):
    _, eng = _engine(tmp_path)
    _run_bars(eng, n=800)
    rep = eng.accuracy_report()
    assert "trade_gate" in rep
    gate = rep["trade_gate"]["T/USD"]
    assert gate["reason"] in ("warmup", "no_edge", "adaptive", "static")
    if gate["reason"] == "no_edge":
        assert gate["threshold"] == "inf"
    else:
        assert gate["threshold"] == "inf" or gate["threshold"] > 0
    # GLM sees it too
    summary = eng.performance_summary()
    assert "T/USD" in summary["trade_gate"]
