"""The multi-timeframe view: every candle size, no peeking at candles that hadn't closed yet."""
import numpy as np
import pandas as pd

from app import minutes, mtf
from app.db import get_settings
from app.features import FEATURES


def _candles(start, n, sec, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    return pd.DataFrame({"ts": start + np.arange(n) * sec, "open": np.r_[100, c[:-1]], "high": c * 1.001,
                         "low": c * 0.999, "close": c, "volume": rng.uniform(1, 2, n)})


def test_every_size_is_a_model_input():
    for tf in ("1m", "5m", "15m", "1h", "4h", "1d"):
        assert f"{tf}_r1" in FEATURES and f"{tf}_vol_z" in FEATURES
    assert len(mtf.MTF_FEATURES) == 48


def test_resample_keeps_only_complete_candles():
    m = _candles(0, 7, 60)  # 7 minutes: one complete 5-minute candle, one incomplete
    r = mtf.resample(m, 300, 60)
    assert list(r["ts"]) == [0]
    assert r["open"].iloc[0] == m["open"].iloc[0] and r["close"].iloc[0] == m["close"].iloc[4]
    assert np.isclose(r["high"].iloc[0], m["high"].iloc[:5].max()) and np.isclose(r["volume"].iloc[0], m["volume"].iloc[:5].sum())


def test_no_peeking_at_candles_that_had_not_closed():
    day = 86400
    t0 = 1_700_006_400 - (1_700_006_400 % day)  # midnight UTC
    h = _candles(t0 - 60 * day, 60 * 24 + 30, 3600, seed=1)
    m = _candles(t0 - 2 * day, 2 * 1440 + 30 * 60, 60, seed=2)
    data = {"1m": m, "5m": mtf.resample(m, 300, 60), "15m": mtf.resample(m, 900, 60), "1h": h,
            "4h": mtf.resample(h, 14400, 3600), "1d": mtf.resample(h, 86400, 3600)}
    # one decision: the hourly candle that opened at t0 + 5h, decided when it closes at t0 + 6h
    f = pd.DataFrame({"ts": [t0 + 5 * 3600]})
    out = mtf.attach(f, "X", 3600, data).iloc[0]
    T = t0 + 6 * 3600
    for tf, sec in mtf.TIMEFRAMES.items():
        feats = mtf.tf_features(data[tf], tf)
        closed = feats[feats["close_ts"] <= T]
        want = closed.iloc[-1][f"{tf}_r1"]
        assert np.isclose(out[f"{tf}_r1"], want), tf
        assert closed.iloc[-1]["close_ts"] <= T
    # the 1d view at 06:00 is yesterday's complete day, not today's unfinished one
    assert np.isclose(out["1d_r1"], mtf.tf_features(data["1d"], "1d").set_index("close_ts").loc[t0, "1d_r1"])


def test_a_gap_in_a_size_gives_nothing_rather_than_old_numbers():
    t0 = 1_700_000_000 - 1_700_000_000 % 3600
    h = _candles(t0 - 100 * 3600, 100, 3600)
    m = _candles(t0 - 600 * 60, 300, 60)  # minutes stop 5 hours before the decision
    data = {"1m": m, "5m": mtf.resample(m, 300, 60), "15m": mtf.resample(m, 900, 60), "1h": h,
            "4h": mtf.resample(h, 14400, 3600), "1d": mtf.resample(h, 86400, 3600)}
    out = mtf.attach(pd.DataFrame({"ts": [t0 - 3600]}), "X", 3600, data).iloc[0]
    assert np.isnan(out["1m_r1"]) and np.isnan(out["5m_r1"]) and np.isnan(out["15m_r1"])
    assert not np.isnan(out["1h_r1"])


def test_minute_history_downloads_and_resumes():
    st = {**get_settings(), "minute_history_days": 2}
    from app.market_data import sync_candles
    sync_candles("BTC/USD", 0)
    minutes.status["coins"].clear()
    minutes.sync(["BTC/USD"], st)
    first, last = minutes.bounds("BTC/USD")
    assert last - first >= 2 * 86400 - 7200
    minutes.sync(["BTC/USD"], {**st, "minute_history_days": 4})  # more history asked for: fetches the older part
    first2, _ = minutes.bounds("BTC/USD")
    assert first2 <= first - 2 * 86400 + 3600
    df = minutes.load("BTC/USD", since=first2, until=first2 + 86400)
    assert len(df) == 1440 and df["ts"].is_monotonic_increasing
    assert df["ts"].diff().dropna().eq(60).all(), "no holes"
