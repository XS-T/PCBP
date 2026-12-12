"""Feature engineering. Pure pandas/numpy — no TA-Lib needed (installs cleanly on Windows)."""
import numpy as np
import pandas as pd

from .mtf import MTF_FEATURES

BASE_FEATURES = [
    "r1", "r3", "r6", "r12", "r24", "vol12", "vol48", "vol_ratio", "rsi14", "macd_h", "bb_pb", "bb_w",
    "atr_pct", "ema20_d", "ema50_d", "ema200_d", "vol_z", "range_pos24", "dd100", "body", "upper_wick",
    "lower_wick", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "btc_r6", "btc_r24", "btc_vol48", "rel_btc24",
]
# + the multi-timeframe view: the same market on 1m, 5m, 15m, 1h, 4h and 1d candles (app/mtf.py)
FEATURES = BASE_FEATURES + MTF_FEATURES


def _rsi(close: pd.Series, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50) / 100


def atr(df: pd.DataFrame, n=14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def build_features(df: pd.DataFrame, btc: pd.DataFrame | None = None) -> pd.DataFrame:
    df = df.copy()
    c = df["close"]
    lr = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    f["ts"] = df["ts"]
    for n in (1, 3, 6, 12, 24):
        f[f"r{n}"] = np.log(c / c.shift(n))
    f["vol12"] = lr.rolling(12).std()
    f["vol48"] = lr.rolling(48).std()
    f["vol_ratio"] = f["vol12"] / f["vol48"]
    f["rsi14"] = _rsi(c)
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    macd = ema12 - ema26
    f["macd_h"] = (macd - macd.ewm(span=9).mean()) / c
    ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pb"] = (c - (ma20 - 2 * sd20)) / (4 * sd20)
    f["bb_w"] = 4 * sd20 / ma20
    f["atr_pct"] = atr(df) / c
    for n in (20, 50, 200):
        f[f"ema{n}_d"] = c / c.ewm(span=n).mean() - 1
    lv = np.log1p(df["volume"])
    f["vol_z"] = ((lv - lv.rolling(48).mean()) / lv.rolling(48).std().replace(0, np.nan)).fillna(0.0)
    hi24, lo24 = df["high"].rolling(24).max(), df["low"].rolling(24).min()
    f["range_pos24"] = (c - lo24) / (hi24 - lo24)
    f["dd100"] = c / df["high"].rolling(100).max() - 1
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    f["body"] = (c - df["open"]) / rng
    f["upper_wick"] = (df["high"] - np.maximum(df["open"], c)) / rng
    f["lower_wick"] = (np.minimum(df["open"], c) - df["low"]) / rng
    t = pd.to_datetime(df["ts"], unit="s", utc=True)
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * t.dt.hour / 24), np.cos(2 * np.pi * t.dt.hour / 24)
    f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * t.dt.dayofweek / 7), np.cos(2 * np.pi * t.dt.dayofweek / 7)

    # Market context: BTC leads most alts
    if btc is not None and len(btc):
        b = btc[["ts", "close"]].copy()
        blr = np.log(b["close"]).diff()
        b["btc_r6"] = np.log(b["close"] / b["close"].shift(6))
        b["btc_r24"] = np.log(b["close"] / b["close"].shift(24))
        b["btc_vol48"] = blr.rolling(48).std()
        f = f.merge(b[["ts", "btc_r6", "btc_r24", "btc_vol48"]], on="ts", how="left")
        f.index = df.index
    else:
        f["btc_r6"], f["btc_r24"], f["btc_vol48"] = f["r6"], f["r24"], f["vol48"]
    f["rel_btc24"] = f["r24"] - f["btc_r24"]
    f["close"] = c.values
    f["atr"] = (f["atr_pct"] * c).values
    return f.replace([np.inf, -np.inf], np.nan)


EXIT_REASONS = {0: "horizon", 1: "stop loss", 2: "take profit"}


def simulate_trades(dec_ts, atr, hourly: pd.DataFrame, horizon_hours: int, st: dict):
    """Realistic outcome of the trade the bot would actually take at each decision time.

    For every decision (made when a candle closes at dec_ts):
      entry  = open of the next hourly candle + measured half-spread/slippage; Alpaca's fee is taken in coin
      stop   = entry - stop_atr_mult * ATR, trailing up behind the highest high so far (if enabled)
      target = entry + tp_atr_mult * ATR
      then hour by hour through the horizon: stop hit (or gapped through) -> sell there; target hit -> sell there;
      both in the same hour -> assume the stop came first (conservative); neither -> sell at the horizon close.
      exit fill = exit price - slippage, fee charged again.
    Returns (net_return, exit_reason_code, valid_mask). net_return is what the account would actually gain.
    """
    dec_ts = np.asarray(dec_ts, dtype=np.int64)
    atr = np.asarray(atr, dtype=float)
    n, H = len(dec_ts), int(horizon_hours)
    net = np.full(n, np.nan)
    reason = np.full(n, -1)
    if n == 0 or len(hourly) < H:
        return net, reason, np.zeros(n, bool)
    hts = hourly["ts"].to_numpy(np.int64)
    O, Hi, Lo, C = (hourly[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    pos = np.searchsorted(hts, dec_ts)
    ok = (pos + H <= len(hts))
    pos_c = np.minimum(pos, len(hts) - H)
    # the path must start right after the decision and not hide a big data gap
    ok &= (hts[pos_c] - dec_ts) < 2 * 3600
    ok &= (hts[pos_c + H - 1] - hts[pos_c]) <= (H - 1) * 3600 * 1.5 + 3600
    ok &= np.isfinite(atr) & (atr > 0)
    idx = pos_c[:, None] + np.arange(H)[None, :]
    o, h, l, c = O[idx], Hi[idx], Lo[idx], C[idx]
    fee, slip = st["fee_rate"], st["slippage"]
    ks, kt = st["stop_atr_mult"], st["tp_atr_mult"]
    entry = o[:, 0] * (1 + slip)
    a = np.where(ok, atr, entry * 0.02)
    stop0, target = entry - ks * a, entry + kt * a
    if st.get("trailing_stop", True):
        prev_high = np.concatenate([entry[:, None], np.maximum.accumulate(h, axis=1)[:, :-1]], axis=1)
        stop = np.maximum(stop0[:, None], prev_high - ks * a[:, None])
    else:
        stop = np.repeat(stop0[:, None], H, axis=1)
    hit_s, hit_t = l <= stop, h >= target[:, None]
    big = H + 1
    first_s = np.where(hit_s.any(1), hit_s.argmax(1), big)
    first_t = np.where(hit_t.any(1), hit_t.argmax(1), big)
    rows = np.arange(n)
    exit_px = c[:, -1].copy()
    reason_v = np.zeros(n, int)
    is_s = (first_s <= first_t) & (first_s < big)           # stop first (ties -> stop)
    is_t = (first_t < first_s) & (first_t < big)
    js = np.minimum(first_s, H - 1)
    exit_px[is_s] = np.minimum(o[rows, js], stop[rows, js])[is_s]   # gap below the stop fills at the open
    exit_px[is_t] = target[is_t]
    reason_v[is_s], reason_v[is_t] = 1, 2
    exit_fill = exit_px * (1 - slip)
    net_v = (1 - fee) ** 2 * exit_fill / entry - 1
    net[ok], reason[ok] = net_v[ok], reason_v[ok]
    return net, reason, ok


def add_realistic_labels(f: pd.DataFrame, hourly: pd.DataFrame, tf_seconds: int, st: dict) -> pd.DataFrame:
    """y = 1 if the trade the bot would really take here makes money after fees, spread, stops and targets
    (plus the min_edge safety margin). fwd_ret = that trade's net return."""
    f = f.copy()
    net, reason, ok = simulate_trades(f["ts"].to_numpy() + tf_seconds, f["atr"].to_numpy(), hourly,
                                      st["horizon_hours"], st)
    f["fwd_ret"] = net
    f["exit_reason"] = reason
    f["y"] = np.where(ok, (net > st["min_edge"]).astype(float), np.nan)
    return f


def label_signature(st: dict) -> str:
    """Everything that defines what a 'win' is. Models trained under a different signature predict a different target."""
    return (f"h{st['horizon_hours']}|tf{st['timeframe']}|fee{st['fee_rate']:.5f}|slip{st['slippage']:.5f}|"
            f"edge{st['min_edge']:.4f}|sl{st['stop_atr_mult']}|tp{st['tp_atr_mult']}|tr{int(bool(st['trailing_stop']))}|v2")


def round_trip_cost(settings: dict) -> float:
    return 2 * (settings["fee_rate"] + settings["slippage"]) + settings["min_edge"]
