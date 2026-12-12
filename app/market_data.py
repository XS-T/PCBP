"""Market data: Alpaca crypto data API (v1beta3, loc=us) + local candle store.

We store 1h candles and resample to 4h locally, so switching timeframe never needs a re-download.
"""
import math
import random
import statistics
from collections import deque
import time
import zlib
from datetime import datetime

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from . import config
from .alpaca_client import AlpacaClient
from .db import Candle, log, session

HOUR = 3600
BENCH = "BTC/USD"  # market-context symbol (BTC leads most alts)

_client = None
_quote_cache: dict[str, tuple[float, float, float]] = {}  # symbol -> (bid, ask, fetched_at)
_spreads: dict[str, deque] = {}


def data_client() -> AlpacaClient:
    global _client
    if _client is None:
        key, secret = config.data_keys()
        _client = AlpacaClient(key, secret, "paper" if key == config.ALPACA_PAPER_KEY else "live")
    return _client


# ---------------- fetching ----------------
def fetch_candles_alpaca(symbol: str, start: int, end: int) -> list[dict]:
    """Hourly bars with open time in [start, end). Oldest first."""
    rows = data_client().bars([symbol], start, end - 1, "1Hour").get(symbol, [])
    out = []
    for b in rows:
        ts = int(datetime.fromisoformat(b["t"].replace("Z", "+00:00")).timestamp())
        if start <= ts < end:
            out.append({"ts": ts, "open": float(b["o"]), "high": float(b["h"]), "low": float(b["l"]),
                        "close": float(b["c"]), "volume": float(b["v"])})
    out.sort(key=lambda x: x["ts"])
    return out


def _refresh_quotes(symbols: list[str]):
    nowt = time.time()
    need = [s for s in symbols if not (s in _quote_cache and nowt - _quote_cache[s][2] < 5)]
    if not need:
        return
    for sym, q in data_client().latest_quotes(need).items():
        bid, ask = float(q.get("bp") or 0), float(q.get("ap") or 0)
        if bid <= 0 and ask <= 0:
            continue
        bid, ask = bid or ask, ask or bid
        _quote_cache[sym] = (bid, ask, nowt)
        mid = (bid + ask) / 2
        _spreads.setdefault(sym, deque(maxlen=500)).append((ask - bid) / mid)


def get_prices(symbols: list[str], side: str = "mid") -> dict[str, float]:
    """Prices from Alpaca's latest quotes (one request for all symbols, cached 5s).
    side: mid | bid (what a market sell gets) | ask (what a market buy pays)."""
    if config.DATA_SOURCE == "synthetic":
        return {s: _synthetic_price(s) for s in symbols}
    _refresh_quotes(symbols)
    out = {}
    for s in symbols:
        if s in _quote_cache:
            bid, ask, _ = _quote_cache[s]
            out[s] = {"bid": bid, "ask": ask}.get(side, (bid + ask) / 2)
    return out


def get_price(symbol: str, side: str = "mid") -> float:
    px = get_prices([symbol], side).get(symbol)
    if px is None:
        raise RuntimeError(f"No Alpaca quote for {symbol}")
    return px


def measured_half_spread() -> float | None:
    """Median half bid/ask spread seen in Alpaca quotes — the real cost of crossing the spread once."""
    samples = [x for d in _spreads.values() for x in d]
    if len(samples) < 20:
        return None
    return float(statistics.median(samples)) / 2


# ---------------- synthetic source (offline demo / tests) ----------------
_SYN_BASE = {"BTC/USD": 60000, "ETH/USD": 3000, "SOL/USD": 150, "AVAX/USD": 30, "DOGE/USD": 0.15, "LINK/USD": 15}


def _synthetic_series(symbol: str, start: int, end: int, price: float | None = None) -> list[dict]:
    rng = random.Random(zlib.crc32(symbol.encode()) + start)
    price = price or _SYN_BASE.get(symbol, 100.0)
    out, drift = [], 0.0
    t = (start // HOUR) * HOUR
    while t < end:
        if rng.random() < 0.01:
            drift = rng.gauss(0, 0.0015)  # regime shifts give the model something learnable
        ret = drift + rng.gauss(0, 0.009)
        o = price
        c = price * math.exp(ret)
        h = max(o, c) * (1 + abs(rng.gauss(0, 0.003)))
        l = min(o, c) * (1 - abs(rng.gauss(0, 0.003)))
        out.append({"ts": t, "open": o, "high": h, "low": l, "close": c, "volume": abs(rng.gauss(1000, 300))})
        price = c
        t += HOUR
    return out


def _synthetic_price(symbol):
    df = load_candles(symbol, "1h", limit=1)
    return float(df["close"].iloc[-1]) if len(df) else _SYN_BASE.get(symbol, 100.0)


# ---------------- storage ----------------
def _upsert(symbol: str, rows: list[dict]):
    if not rows:
        return 0
    with session() as s:
        for i in range(0, len(rows), 500):
            batch = [{"symbol": symbol, **r} for r in rows[i:i + 500]]
            stmt = sqlite_insert(Candle).values(batch)
            stmt = stmt.on_conflict_do_update(
                index_elements=["symbol", "ts"],
                set_={k: stmt.excluded[k] for k in ("open", "high", "low", "close", "volume")})
            s.execute(stmt)
    return len(rows)


def last_ts(symbol: str):
    with session() as s:
        return s.scalar(select(func.max(Candle.ts)).where(Candle.symbol == symbol))


EARLIEST = 1420070400  # 2015-01-01: ask Alpaca for everything; it returns from when it has data


def first_ts(symbol: str):
    with session() as s:
        return s.scalar(select(func.min(Candle.ts)).where(Candle.symbol == symbol))


def _fetch(symbol, start, end, seed_price=None):
    if config.DATA_SOURCE == "synthetic":
        return _synthetic_series(symbol, start, end, seed_price)
    return fetch_candles_alpaca(symbol, start, end)


def sync_candles(symbol: str, history_days: int) -> int:
    """Keep the local store complete: all history Alpaca has (history_days=0) or the last N days, plus the
    newest closed hourly candles. Older history is fetched backwards once if the store started later."""
    from .db import get_setting, set_setting
    now = int(time.time())
    end = (now // HOUR) * HOUR  # only fully closed candles
    if history_days and history_days > 0:
        target = end - history_days * 86400
    else:
        target = end - 5 * 365 * 86400 if config.DATA_SOURCE == "synthetic" else EARLIEST
    latest = last_ts(symbol)
    n = 0
    if latest is None:
        rows = _fetch(symbol, target, end)
        n = _upsert(symbol, rows)
        first = rows[0]["ts"] if rows else None
        log(f"Downloaded {n:,} hourly candles for {symbol}"
            + (f" (from {time.strftime('%Y-%m-%d', time.gmtime(first))})" if first else " — Alpaca returned none"))
        set_setting(f"history_from_{symbol}", target)
        return n
    # forward: newest candles (re-pull the last 2h in case Alpaca revised them)
    start = latest + HOUR if config.DATA_SOURCE == "synthetic" else latest - 2 * HOUR
    if start < end:
        prev = load_candles(symbol, "1h", limit=1)
        n += _upsert(symbol, _fetch(symbol, start, end, float(prev["close"].iloc[-1]) if len(prev) else None))
    # backward: history older than what's stored, fetched once per target
    first = first_ts(symbol)
    if first and first > target + 86400 and (get_setting(f"history_from_{symbol}") or 10**12) > target:
        if config.DATA_SOURCE == "synthetic":
            older = []  # synthetic series is generated forward only
        else:
            older = fetch_candles_alpaca(symbol, target, first)
        k = _upsert(symbol, older)
        n += k
        set_setting(f"history_from_{symbol}", target)
        if k:
            log(f"Downloaded {k:,} older hourly candles for {symbol} "
                f"(now from {time.strftime('%Y-%m-%d', time.gmtime(first_ts(symbol)))})")
    return n


def refetch(symbol: str, start: int, end: int) -> int:
    """Correction: throw away stored candles in [start, end] and download them again from Alpaca."""
    if config.DATA_SOURCE == "synthetic":
        return 0
    start, end = (start // HOUR) * HOUR, (end // HOUR + 1) * HOUR
    rows = fetch_candles_alpaca(symbol, start, end)
    with session() as s:
        s.query(Candle).filter(Candle.symbol == symbol, Candle.ts >= start, Candle.ts < end).delete()
    n = _upsert(symbol, rows)
    log(f"Re-downloaded {n} hourly candles for {symbol} from Alpaca "
        f"({time.strftime('%Y-%m-%d %H:%M', time.gmtime(start))} to {time.strftime('%Y-%m-%d %H:%M', time.gmtime(end))} UTC)")
    return n


def load_candles(symbol: str, timeframe: str = "1h", limit: int | None = None) -> pd.DataFrame:
    with session() as s:
        q = select(Candle.ts, Candle.open, Candle.high, Candle.low, Candle.close, Candle.volume) \
            .where(Candle.symbol == symbol).order_by(Candle.ts.desc())
        if limit:
            q = q.limit(limit * (4 if timeframe == "4h" else 1) + 8)
        rows = s.execute(q).all()
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]).sort_values("ts")
    df = df.drop_duplicates("ts").reset_index(drop=True)
    if timeframe == "4h" and len(df):
        df = resample_4h(df)
    if limit:
        df = df.tail(limit).reset_index(drop=True)
    return df


def load_candles_between(symbol: str, since: int | None, until: int | None = None) -> pd.DataFrame:
    """Hourly candles with open time in [since, until)."""
    with session() as s:
        q = select(Candle.ts, Candle.open, Candle.high, Candle.low, Candle.close, Candle.volume) \
            .where(Candle.symbol == symbol)
        if since is not None:
            q = q.where(Candle.ts >= since)
        if until is not None:
            q = q.where(Candle.ts < until)
        rows = s.execute(q.order_by(Candle.ts)).all()
    return pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"]).drop_duplicates("ts") \
        .reset_index(drop=True)


def resample_4h(df: pd.DataFrame) -> pd.DataFrame:
    g = df.assign(bucket=(df["ts"] // (4 * HOUR)) * (4 * HOUR)).groupby("bucket")
    out = pd.DataFrame({
        "ts": g["ts"].min().index,
        "open": g["open"].first().values,
        "high": g["high"].max().values,
        "low": g["low"].min().values,
        "close": g["close"].last().values,
        "volume": g["volume"].sum().values,
        "n": g["ts"].count().values,
    })
    return out[out["n"] == 4].drop(columns="n").reset_index(drop=True)  # drop incomplete buckets


def tf_seconds(timeframe: str) -> int:
    return {"1h": HOUR, "4h": 4 * HOUR}[timeframe]
