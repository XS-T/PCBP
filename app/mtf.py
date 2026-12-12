"""The multi-timeframe view: every prediction sees the market on 1m, 5m, 15m, 1h, 4h and 1d candles at once.

For each candle size the same eight numbers are measured (momentum over 1, 4 and 16 candles, volatility, RSI,
distance from the 20-candle average, position in the 20-candle range, unusual volume) and attached to every
decision as `<size>_<name>` columns, e.g. `1d_r16` = the last 16 days' move, `1m_vol16` = the last 16 minutes'
volatility.

No peeking: at a decision made when a candle closes at time T, each size contributes only its candles that had
closed by T. A size whose newest closed candle is stale (data gap) contributes nothing for that decision (NaN),
and the models handle missing values.

1m, 5m and 15m are built from the 1-minute store (app/minutes.py); 1h, 4h and 1d from the hourly store.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TIMEFRAMES = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
NAMES = ["r1", "r4", "r16", "vol16", "rsi14", "ema20_d", "range_pos20", "vol_z"]
MTF_FEATURES = [f"{tf}_{n}" for tf in TIMEFRAMES for n in NAMES]
STALE_CANDLES = 3  # a size's newest closed candle may be at most this many candles old


def resample(df: pd.DataFrame, seconds: int, base: int) -> pd.DataFrame:
    """Candles of `base` seconds -> candles of `seconds`, keeping only complete ones."""
    if df.empty or seconds == base:
        return df.reset_index(drop=True)
    need = seconds // base
    g = df.assign(bucket=(df["ts"] // seconds) * seconds).groupby("bucket")
    out = pd.DataFrame({"ts": g["ts"].min().index, "open": g["open"].first().values, "high": g["high"].max().values,
                        "low": g["low"].min().values, "close": g["close"].last().values,
                        "volume": g["volume"].sum().values, "n": g["ts"].count().values})
    return out[out["n"] == need].drop(columns="n").reset_index(drop=True)


def _rsi(c: pd.Series, n=14) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50) / 100


def tf_features(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """The eight measurements for one candle size, keyed by each candle's CLOSE time."""
    sec = TIMEFRAMES[tf]
    if df.empty:
        return pd.DataFrame(columns=["close_ts"] + [f"{tf}_{n}" for n in NAMES])
    c = df["close"].astype(float)
    lr = np.log(c).diff()
    f = pd.DataFrame({"close_ts": df["ts"].astype(np.int64) + sec})
    f[f"{tf}_r1"] = np.log(c / c.shift(1))
    f[f"{tf}_r4"] = np.log(c / c.shift(4))
    f[f"{tf}_r16"] = np.log(c / c.shift(16))
    f[f"{tf}_vol16"] = lr.rolling(16).std()
    f[f"{tf}_rsi14"] = _rsi(c)
    f[f"{tf}_ema20_d"] = c / c.ewm(span=20, adjust=False).mean() - 1
    hi, lo = df["high"].rolling(20).max(), df["low"].rolling(20).min()
    f[f"{tf}_range_pos20"] = (c - lo) / (hi - lo).replace(0, np.nan)
    lv = np.log1p(df["volume"].astype(float))
    f[f"{tf}_vol_z"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std().replace(0, np.nan)
    return f.replace([np.inf, -np.inf], np.nan)


def frames(symbol: str, since: int | None = None, until: int | None = None) -> dict[str, pd.DataFrame]:
    """Candles of every size for one coin. `since` is the earliest decision time that will be asked about; enough
    extra history is loaded before it for every measurement to warm up."""
    from . import minutes
    from .market_data import load_candles, load_candles_between
    out = {}
    warm = 60  # candles of warm-up per size
    m = minutes.load(symbol, None if since is None else since - warm * 900, until)
    out["1m"] = m
    out["5m"] = resample(m, 300, 60)
    out["15m"] = resample(m, 900, 60)
    if since is None:
        h = load_candles(symbol, "1h")
    else:
        h = load_candles_between(symbol, since - warm * 86400, until)
    out["1h"] = h
    out["4h"] = resample(h, 14400, 3600)
    out["1d"] = resample(h, 86400, 3600)
    return out


def attach(f: pd.DataFrame, symbol: str, tfs: int, data: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Add every MTF column to a feature frame `f` (one row per decision; f.ts = the decision candle's open time,
    the decision is made when it closes at f.ts + tfs)."""
    f = f.copy()
    if f.empty:
        for col in MTF_FEATURES:
            f[col] = np.nan
        return f
    dec = (f["ts"].astype(np.int64) + int(tfs)).to_numpy()
    if data is None:
        data = frames(symbol, int(dec.min()) - 1, int(dec.max()) + 1)
    order = np.argsort(dec, kind="stable")
    left = pd.DataFrame({"dec": dec[order], "_row": order})
    for tf, sec in TIMEFRAMES.items():
        cols = [f"{tf}_{n}" for n in NAMES]
        feats = tf_features(data.get(tf, pd.DataFrame()), tf)
        if feats.empty:
            for col in cols:
                f[col] = np.nan
            continue
        feats = feats.sort_values("close_ts")
        m = pd.merge_asof(left, feats.rename(columns={"close_ts": "dec_src"}), left_on="dec", right_on="dec_src",
                          direction="backward")
        stale = (m["dec"] - m["dec_src"]) > STALE_CANDLES * sec
        m.loc[stale | m["dec_src"].isna(), cols] = np.nan
        vals = np.full((len(f), len(cols)), np.nan)
        vals[m["_row"].to_numpy()] = m[cols].to_numpy(dtype=float)
        for i, col in enumerate(cols):
            f[col] = vals[:, i]
    return f
