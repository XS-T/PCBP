"""Learning: realistic trade grading, finding real patterns (and not inventing them), and the full pipeline."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from app.features import FEATURES, add_realistic_labels, build_features, simulate_trades

ST = {"fee_rate": 0.0025, "slippage": 0.0005, "stop_atr_mult": 2.0, "tp_atr_mult": 4.0, "trailing_stop": False,
      "horizon_hours": 6, "min_edge": 0.004}


def _path(opens, highs, lows, closes, t0=1_700_000_000):
    n = len(opens)
    return pd.DataFrame({"ts": t0 + 3600 * np.arange(n), "open": opens, "high": highs, "low": lows, "close": closes,
                         "volume": np.ones(n)})


def _sim(df, atr=1.0, H=6, st=ST):
    net, reason, ok = simulate_trades([int(df["ts"].iloc[0])], [atr], df, H, st)
    assert ok[0]
    return net[0], int(reason[0])


def test_flat_market_loses_exactly_the_costs():
    df = _path([100] * 6, [100] * 6, [100] * 6, [100] * 6)
    net, reason = _sim(df)
    expected = (1 - 0.0025) ** 2 * (100 * (1 - 0.0005)) / (100 * (1 + 0.0005)) - 1
    assert reason == 0 and abs(net - expected) < 1e-12 and net < 0


def test_take_profit_and_stop_loss():
    up = _path([100] * 6, [100, 101, 105, 100, 100, 100], [100] * 6, [100] * 6)
    net, reason = _sim(up)            # target = entry + 4*ATR ≈ 104.05 → hit in hour 3
    assert reason == 2 and net > 0.03
    down = _path([100] * 6, [100] * 6, [100, 99, 97, 100, 100, 100], [100] * 6)
    net, reason = _sim(down)          # stop = entry - 2*ATR ≈ 98.05 → hit in hour 3
    assert reason == 1 and -0.03 < net < 0


def test_same_hour_stop_and_target_counts_as_the_stop():
    both = _path([100] * 6, [100, 106, 100, 100, 100, 100], [100, 94, 100, 100, 100, 100], [100] * 6)
    _net, reason = _sim(both)
    assert reason == 1, "conservative: when both are hit in one hour, assume the stop came first"


def test_gap_through_the_stop_fills_at_the_open():
    gap = _path([100, 100, 90, 90, 90, 90], [100, 100, 90, 90, 90, 90], [100, 100, 89, 89, 89, 89], [100, 100, 90, 90, 90, 90])
    net, reason = _sim(gap)
    assert reason == 1 and net < -0.09, "a gap below the stop fills at the (worse) open, not the stop price"


def _series(phi, n=9000, seed=1):
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    eps = rng.normal(0, 0.006, n)
    for i in range(1, n):
        r[i] = phi * r[i - 1] + eps[i]
    c = 1000 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]]
    hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.001, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.001, n)))
    return pd.DataFrame({"ts": 1_700_000_000 + 3600 * np.arange(n), "open": o, "high": hi, "low": lo, "close": c,
                         "volume": rng.lognormal(0, 0.5, n)})


def _holdout_auc(df):
    """Train on the older 80%, score on the newest 20% it never saw. No costs and wide stops here, so the label is
    the next hour's direction: this checks the model can learn at all (costs are covered by the grading tests)."""
    from app.models import GBM
    st = {**ST, "fee_rate": 0.0, "slippage": 0.0, "stop_atr_mult": 50.0, "tp_atr_mult": 50.0, "horizon_hours": 1,
          "trailing_stop": False, "min_edge": 0.0}
    from app import mtf
    empty = df.iloc[0:0]
    data = {"1m": empty, "5m": empty, "15m": empty, "1h": df, "4h": mtf.resample(df, 14400, 3600),
            "1d": mtf.resample(df, 86400, 3600)}  # the full input set, every candle size the series has
    f = mtf.attach(build_features(df), "X", 3600, data)
    f = add_realistic_labels(f, df, 3600, st).dropna(subset=["y"] + FEATURES[:20])
    assert f["y"].nunique() == 2
    cut = int(len(f) * 0.8)
    tr, te = f.iloc[:cut - 10], f.iloc[cut:]
    m = GBM().fit(tr[FEATURES], tr["y"])
    return roc_auc_score(te["y"], m.predict_proba(te)[:, 1])


def test_model_finds_a_real_pattern_on_unseen_data():
    auc = _holdout_auc(_series(phi=0.3))
    assert auc > 0.56, f"momentum is learnable here, yet unseen-data AUC was only {auc:.3f}"


def test_model_does_not_invent_a_pattern_in_noise():
    auc = _holdout_auc(_series(phi=0.0, seed=2))
    assert auc < 0.55, f"pure noise scored AUC {auc:.3f} on unseen data: that would be overfitting"


def test_training_pipeline_trains_predicts_and_grades(alpaca, settings_restore):
    from app import market_data as md
    from app.db import ModelVersion, Prediction, get_settings, session, set_setting
    from app.engine import engine
    from app.learner import brain
    set_setting("symbols", ["BTC/USD", "ETH/USD"])
    set_setting("history_days", 0)
    for s in ("BTC/USD", "ETH/USD"):
        assert md.sync_candles(s, 0) > 1000
    r = brain.train("test")
    assert r.get("ok"), r
    with session() as s:
        mv = s.get(ModelVersion, brain.version)
        assert mv.status == "champion" and (mv.metrics.get("holdout") or {}).get("auc") is not None
    st = get_settings()
    set_setting("trading_enabled", False)  # this test is about predicting and grading, not orders
    tfs = md.tf_seconds(st["timeframe"])
    latest_close = int(md.load_candles("BTC/USD", st["timeframe"])["ts"].iloc[-1]) + tfs
    engine.on_new_bar(get_settings(), latest_close)
    with session() as s:
        made = s.query(Prediction).filter(Prediction.ts == latest_close).all()
        assert sorted(p.symbol for p in made) == ["BTC/USD", "ETH/USD"], "one prediction per coin on the newest candle"
        assert all(0 < p.prob < 1 and p.features and p.resolve_ts > p.ts for p in made)
        # grading: the same kind of prediction, placed far enough in the past that its outcome is known
        tmpl = made[0]
        past = latest_close - 4 * 86400
        price = float(md.load_candles("BTC/USD", "1h").set_index("ts")["close"][past - 3600])
        s.add(Prediction(symbol="BTC/USD", timeframe=tmpl.timeframe, ts=past, price=price, prob_raw=0.6, prob=0.6,
                         model_version=tmpl.model_version, horizon=tmpl.horizon, features=tmpl.features,
                         resolve_ts=past + st["horizon_hours"] * 3600, resolved=False))
    engine.resolve_predictions(get_settings())
    with session() as s:
        p = s.query(Prediction).filter(Prediction.ts == past).first()
        assert p.resolved and p.net_return is not None and p.exit_reason in ("horizon", "stop loss", "take profit")
        assert p.outcome in (0, 1), "graded as the trade it would have been"
