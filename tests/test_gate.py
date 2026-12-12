"""Predictions first: trade data only teaches once graded predictions have proven good."""
import numpy as np
import pytest

from app.db import ModelVersion, Prediction, Trade, get_settings, now, session, set_setting
from app.features import FEATURES
from app.learner import brain


@pytest.fixture
def clean():
    with session() as s:
        s.query(Prediction).delete()
        s.query(Trade).delete()
        mv = ModelVersion(path="", timeframe="1h", horizon=24, n_samples=1, status="retired",
                          metrics={"holdout": {"auc": 0.60}})
        s.add(mv)
        s.flush()
        vid = mv.id
    old = brain.version
    brain.version = vid
    yield vid
    brain.version = old
    set_setting("trade_learning_gate", True)
    with session() as s:
        s.query(Prediction).delete()
        s.query(Trade).delete()


def _graded(n, prob=0.45, win_rate=0.45, seed=0):
    rng = np.random.default_rng(seed)
    t = now()
    with session() as s:
        for i in range(n):
            s.add(Prediction(symbol="BTC/USD", timeframe="1h", ts=t - (n - i) * 3600, price=100.0, prob_raw=prob, prob=prob,
                             model_version=1, horizon=24, resolve_ts=t, resolved=True,
                             outcome=int(rng.random() < win_rate), net_return=0.0, features={}))


def _trades(n=40):
    f = {k: 0.1 for k in FEATURES}
    with session() as s:
        for i in range(n):
            s.add(Trade(symbol="BTC/USD", mode="paper", qty=1, entry_price=100, exit_price=101, entry_ts=now() - 90000 - i,
                        exit_ts=now() - i, fees=0.1, pnl=1.0 if i % 2 else -1.0, pnl_pct=0.01 if i % 2 else -0.01,
                        reason="test", prob=0.6, features=f))


def test_trades_wait_until_predictions_prove_good(clean):
    _trades()
    st = get_settings()
    g = brain.prediction_gate(st)
    assert not g["ok"] and not g["checks"][0]["ok"], "no graded predictions yet"
    assert brain.trade_samples(st).empty, "trades are kept but don't teach yet"
    brain.refit_meta()
    assert brain.meta is None, "the losing-setups filter waits too"

    _graded(300, prob=0.45, win_rate=0.45)
    g = brain.prediction_gate(st)
    assert g["ok"], g
    assert len(brain.trade_samples(st)) == 40, "every trade kept while waiting teaches the moment it opens"


def test_overconfident_or_unskilled_models_stay_gated(clean):
    _trades()
    _graded(300, prob=0.70, win_rate=0.35)  # says 70%, wins 35%
    st = get_settings()
    g = brain.prediction_gate(st)
    assert not g["ok"] and not [c for c in g["checks"] if c["name"] == "Honest confidence"][0]["ok"]
    with session() as s:
        s.query(Prediction).delete()
        s.get(ModelVersion, clean).metrics = {"holdout": {"auc": 0.52}}
    _graded(300, prob=0.45, win_rate=0.45)
    g = brain.prediction_gate(st)
    assert not g["ok"] and not g["checks"][1]["ok"], "a coin-flip model doesn't unlock trade data"


def test_gate_can_be_turned_off(clean):
    _trades()
    set_setting("trade_learning_gate", False)
    assert brain.prediction_gate(get_settings())["ok"]
    assert len(brain.trade_samples(get_settings())) == 40


def test_no_buying_at_all_until_predictions_prove_accurate(clean, alpaca, settings_restore):
    from app.engine import engine
    from test_trading import _signal
    for k in ("max_total_invested_usd", "max_per_coin_usd", "max_per_trade_usd", "max_daily_spend_usd"):
        set_setting(k, 0)
    set_setting("use_meta_filter", False)
    set_setting("trading_enabled", True)
    set_setting("lock_trading_until_proven", True)
    engine.entries(get_settings(), _signal(alpaca, 21))
    assert engine.open_positions() == [], "a strong signal, but the predictions haven't proven themselves"
    assert engine.status["trading_locked"] is True
    _graded(300, prob=0.45, win_rate=0.45)
    engine.entries(get_settings(), _signal(alpaca, 22))
    assert len(engine.open_positions()) == 1, "proven: the same kind of signal trades"
    assert engine.status["trading_locked"] is False
    for p in engine.open_positions():
        engine.close_position(p.id, "test cleanup")


def test_going_live_needs_proven_predictions(clean, monkeypatch):
    from fastapi.testclient import TestClient
    from app import api, config
    monkeypatch.setattr(config, "DATA_SOURCE", "alpaca")
    set_setting("lock_trading_until_proven", True)
    c = TestClient(api.app)
    r = c.post("/api/mode", json={"mode": "live", "confirm": "GO LIVE"},
               headers={"X-Internal-Token": "i" * 32, "X-Acting-User": "alice", "X-Requested-With": "dashboard"})
    assert r.status_code == 400 and "proven" in r.json()["detail"]
