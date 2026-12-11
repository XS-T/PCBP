"""Predictions first, then trading; and every closed trade teaches the model."""

from __future__ import annotations

from collections import deque

import numpy as np

from pcbp.config import BotConfig
from pcbp.control import Controller
from pcbp.engine import TradingEngine
from pcbp.memory import Memory
from pcbp.neural import NeuralOnlineModel
from pcbp.paper import PaperBroker
from pcbp.synth import synthetic_bars


def _engine(tmp_path, **kw):
    cfg = BotConfig(symbols=["BTC/USD"], data_dir=str(tmp_path / "data"), fee_aware_gating=False,
                    confidence_threshold=1e-4, **kw)
    broker = PaperBroker()
    return cfg, TradingEngine(cfg, broker), broker


def _feed(engine, broker, n=400, seed=3, start=0):
    out = []
    for bar in list(synthetic_bars(n=n + start, seed=seed))[start:]:
        broker.mark_price("BTC/USD", bar.close)
        out.append(engine.on_bar("BTC/USD", bar))
    return out


def _journal(engine, kind):
    return [e for e in engine.memories["BTC/USD"].read_journal(100_000) if e.get("type") == kind]


def test_no_buying_until_predictions_prove_accurate(tmp_path):
    cfg, eng, broker = _engine(tmp_path)
    res = _feed(eng, broker, 400)
    assert eng.stats.trades == 0 and broker.orders == [], "locked: still learning, never buying"
    assert eng.stats.learning_updates > 300
    assert any(r["action"] == "locked" for r in res)
    locked = _journal(eng, "trading_locked")
    assert locked and "graded predictions" in " ".join(locked[0]["reasons"])

    # prove it: enough outcomes and a real edge -> unlocks, and the journal says so
    st = eng.models["BTC/USD"].stats
    st.directional_hits, st.directional_misses = 700, 400
    st.recent_outcomes = deque([1] * 120 + [0] * 80, maxlen=st.rolling_window)
    ok, why = eng.trading_unlocked("BTC/USD")
    assert ok and why == []
    assert _journal(eng, "trading_unlocked")

    # a coin-flip track record locks it again
    st.recent_outcomes = deque([1, 0] * 100, maxlen=st.rolling_window)
    ok, why = eng.trading_unlocked("BTC/USD")
    assert not ok and "recent direction accuracy" in why[0]


def test_selling_is_never_locked(tmp_path):
    cfg, eng, broker = _engine(tmp_path)
    _feed(eng, broker, 60)  # warm up the window
    broker.submit_order("BTC/USD", 1.0, "buy")  # a position the bot holds
    eng.models["BTC/USD"].predict = lambda x: -0.01
    r = _feed(eng, broker, 1, seed=3, start=60)[0]
    assert r["action"] == "sell", "closing a position is allowed while buying is locked"


def test_closed_trades_teach_the_model_and_survive_restarts(tmp_path):
    cfg, eng, broker = _engine(tmp_path, lock_trading_until_proven=False)
    _feed(eng, broker, 600)
    lessons = _journal(eng, "trade_lesson")
    assert eng.stats.trades >= 2 and lessons, "round trips happened and were turned into lessons"
    m = eng.models["BTC/USD"]
    assert m.stats.trade_lessons == len([x for x in lessons if x["learned"]])
    fee_rt = 2 * cfg.fee_bps / 10_000
    assert abs(lessons[0]["realized_return"] - (np.log(lessons[0]["exit_price"] / lessons[0]["entry_price"]) - fee_rt)) < 1e-12
    # an open position's entry is persisted, so a restart can still learn from its close
    if eng.open_trades.get("BTC/USD"):
        eng.memories["BTC/USD"].save_model(m)
        cfg2 = BotConfig(symbols=["BTC/USD"], data_dir=cfg.data_dir)
        assert TradingEngine(cfg2, broker).open_trades.get("BTC/USD") == eng.open_trades["BTC/USD"]
    # the lesson counters are saved with the model
    mem = Memory(cfg.data_dir, "BTC/USD")
    mem.save_model(m)
    assert mem.load_model().stats.trade_lessons == m.stats.trade_lessons


def test_a_trade_lesson_moves_the_prediction_toward_the_real_result():
    rng = np.random.default_rng(0)
    m = NeuralOnlineModel(seed=1)
    for x in rng.normal(size=(300, 12)):
        m.update(x, float(rng.normal(0, 0.001)))
    x = rng.normal(size=12)
    before = m.predict(x)
    hits = m.stats.directional_hits
    m.learn_from_trade(x, 0.02, weight=3.0)
    assert m.predict(x) > before, "a winning trade makes that setup look better"
    assert m.stats.directional_hits == hits, "trades never touch the prediction track record"
    assert m.learn_from_trade(np.full(12, np.nan), 0.01) is None and m.learn_from_trade(x, float("nan")) is None


def test_closing_from_the_hub_also_teaches(tmp_path):
    cfg, eng, broker = _engine(tmp_path, lock_trading_until_proven=False)
    _feed(eng, broker, 600)
    if not eng.open_trades.get("BTC/USD"):  # make sure a bot position is open
        eng.models["BTC/USD"].predict = lambda x: 0.01
        _feed(eng, broker, 1, start=600)
    n = eng.models["BTC/USD"].stats.trade_lessons
    Controller(cfg, eng, broker, offline=True).close("BTC/USD", "hub:alice")
    assert eng.models["BTC/USD"].stats.trade_lessons == n + 1
    assert _journal(eng, "trade_lesson")[-1]["reason"] == "closed by hub:alice"
    assert "BTC/USD" not in eng.open_trades


def test_settings_are_validated():
    c = BotConfig(unlock_min_outcomes=-5, unlock_min_accuracy=0.2, trade_lesson_weight=99)
    assert c.unlock_min_outcomes == 0 and c.unlock_min_accuracy == 0.53 and c.trade_lesson_weight == 3.0
    assert BotConfig().lock_trading_until_proven is True and BotConfig().learn_from_trades is True
