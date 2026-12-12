"""1-minute candles: every bit of history Alpaca has, for every coin the bot watches.

They feed the multi-timeframe view (app/mtf.py): 1m, 5m and 15m candles are built from them; 1h, 4h and 1d come
from the hourly store. The first download runs in the background (Alpaca returns 10,000 candles per request, so
all history is a few hundred requests per coin) and the bot keeps working meanwhile; after that, each sync only
fetches the newest minutes. The download continues where it left off after a restart.
"""
from __future__ import annotations

import math
import random
import sqlite3
import threading
import time
import zlib
from datetime import datetime

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from . import config
from .db import MinuteCandle, get_setting, log, now, session, set_setting

MIN = 60
CHUNK = 7 * 86400  # one week of minutes per request window (~10,080 candles, one or two pages)
status: dict = {"running": False, "coins": {}, "done": False}
_lock = threading.Lock()


# ------------------------------------------------------------------ fetching
def _alpaca(sym: str, start: int, end: int) -> list[dict]:
    from .market_data import data_client
    rows = data_client().bars([sym], start, end - 1, "1Min").get(sym, [])
    out = []
    for b in rows:
        ts = int(datetime.fromisoformat(b["t"].replace("Z", "+00:00")).timestamp())
        if start <= ts < end:
            out.append({"ts": ts, "open": float(b["o"]), "high": float(b["h"]), "low": float(b["l"]),
                        "close": float(b["c"]), "volume": float(b["v"])})
    return out


def _synthetic(sym: str, start: int, end: int) -> list[dict]:
    """Demo mode: minutes that add up to the synthetic hourly candles (same open, close, high and low)."""
    from .market_data import load_candles_between
    hourly = load_candles_between(sym, start - 3600, end)
    out = []
    for h in hourly.itertuples():
        rng = random.Random(zlib.crc32(sym.encode()) + int(h.ts))
        pts = [h.open]
        steps = [rng.gauss(0, 1) for _ in range(60)]
        drift = math.log(h.close / h.open)
        walk, cum = [], 0.0
        for s in steps:
            cum += s
            walk.append(cum)
        span = max(math.log(h.high / h.low), 1e-6)
        scale = span / (max(walk) - min(walk) + 1e-9) * 0.5
        for i in range(1, 61):  # bridge from open to close
            pts.append(h.open * math.exp(drift * i / 60 + scale * (walk[i - 1] - walk[-1] * i / 60)))
        pts[-1] = h.close
        for i in range(60):
            ts = int(h.ts) + i * MIN
            if not (start <= ts < end):
                continue
            o, c = pts[i], pts[i + 1]
            out.append({"ts": ts, "open": o, "high": min(max(o, c) * 1.0004, h.high), "low": max(min(o, c) * 0.9996, h.low),
                        "close": c, "volume": float(h.volume) / 60})
    return out


def fetch(sym: str, start: int, end: int) -> list[dict]:
    return _synthetic(sym, start, end) if config.DATA_SOURCE == "synthetic" else _alpaca(sym, start, end)


# ------------------------------------------------------------------ storage
def upsert(sym: str, rows: list[dict]) -> int:
    with session() as s:
        for i in range(0, len(rows), 2000):
            stmt = sqlite_insert(MinuteCandle).values([{"symbol": sym, **r} for r in rows[i:i + 2000]])
            s.execute(stmt.on_conflict_do_update(index_elements=["symbol", "ts"],
                                                 set_={k: stmt.excluded[k] for k in ("open", "high", "low", "close", "volume")}))
    return len(rows)


def bounds(sym: str) -> tuple[int | None, int | None]:
    with session() as s:
        return (s.scalar(select(func.min(MinuteCandle.ts)).where(MinuteCandle.symbol == sym)),
                s.scalar(select(func.max(MinuteCandle.ts)).where(MinuteCandle.symbol == sym)))


def load(sym: str, since: int | None = None, until: int | None = None) -> pd.DataFrame:
    """Fast read straight from SQLite (millions of rows: no ORM objects)."""
    q = "select ts, open, high, low, close, volume from minute_candles where symbol = ?"
    args: list = [sym]
    if since is not None:
        q += " and ts >= ?"
        args.append(int(since))
    if until is not None:
        q += " and ts < ?"
        args.append(int(until))
    from .db import engine as db_engine
    con = sqlite3.connect(db_engine.url.database, timeout=30)
    chunks = []
    try:
        # chunked into numpy: a coin's full history is millions of rows, and building them as Python objects
        # first (pandas.read_sql) needs ~1.2 GB per coin, enough to get the container killed for memory
        cur = con.execute(q + " order by ts", args)
        while True:
            rows = cur.fetchmany(200_000)
            if not rows:
                break
            chunks.append(np.array(rows, dtype=float))
    finally:
        con.close()
    cols = ["ts", "open", "high", "low", "close", "volume"]
    arr = np.concatenate(chunks) if chunks else np.empty((0, len(cols)))
    del chunks
    df = pd.DataFrame(arr, columns=cols)
    df["ts"] = df["ts"].astype(np.int64)
    return df.drop_duplicates("ts").reset_index(drop=True)


# ------------------------------------------------------------------ sync
def _target_start(sym: str, st: dict) -> int:
    days = int(st.get("minute_history_days", 0) or 0)
    end = (now() // MIN) * MIN
    if config.DATA_SOURCE == "synthetic":
        days = days or 30  # demo: a month of generated minutes is plenty
    if days > 0:
        return end - days * 86400
    from .market_data import first_ts
    first_hour = first_ts(sym)  # Alpaca has minutes from about when it has hours
    return int(first_hour) if first_hour else end - 365 * 86400


def sync(symbols: list[str], st: dict) -> int:
    """Newest minutes for every coin, then (once) older history backwards in week-sized chunks. Resumable."""
    with _lock:
        if status["running"]:
            return 0
        status["running"] = True
    added = 0
    try:
        end = (now() // MIN) * MIN
        for sym in symbols:
            c = status["coins"].setdefault(sym, {})
            try:
                first, last = bounds(sym)
                target = _target_start(sym, st)
                if last is None:  # nothing yet: start with the most recent week so features work right away
                    first = last = max(target, end - CHUNK)
                    added += upsert(sym, fetch(sym, first, end))
                    first, last = bounds(sym)
                    if first is None:
                        c.update(ok=True, note="Alpaca has no 1-minute candles for this coin", done=True)
                        continue
                else:
                    added += upsert(sym, fetch(sym, max(int(last) - 5 * MIN, target), end))
                # backwards, oldest part last; remember where Alpaca's history really starts
                floor = get_setting(f"minutes_floor_{sym}")
                lo = int(first)
                while lo > target + MIN and not (floor and lo <= int(floor)):
                    a = max(target, lo - CHUNK)
                    rows = fetch(sym, a, lo)
                    added += upsert(sym, rows)
                    c.update(ok=True, from_ts=a, target=target, synced_at=now(),
                             pct=round(100 * (end - a) / max(end - target, 1), 1))
                    if not rows:
                        empty = c.get("empty_chunks", 0) + 1
                        c["empty_chunks"] = empty
                        if empty >= 4:  # a month with nothing: that's where Alpaca's history begins
                            set_setting(f"minutes_floor_{sym}", a)
                            break
                    else:
                        c["empty_chunks"] = 0
                    lo = a
                first, last = bounds(sym)
                c.update(ok=True, done=True, pct=100.0, synced_at=now(), first=first, last=last)
            except Exception as e:  # noqa: BLE001  (one coin failing never stops the others)
                c.update(ok=False, error=f"{type(e).__name__}: {e}"[:200], synced_at=now())
        was_done = status["done"]
        status["done"] = all(status["coins"].get(s, {}).get("done") for s in symbols)
        if status["done"] and not was_done and added > 1000:
            log(f"1-minute history complete for {len(symbols)} coins")
        return added
    finally:
        status["running"] = False


def sync_in_background(symbols: list[str], st: dict, min_interval: float = 50.0):
    """Called every engine tick; runs at most once per `min_interval` seconds and never blocks the tick."""
    if status["running"] or time.time() - status.get("started_at", 0) < min_interval:
        return
    status["started_at"] = time.time()
    threading.Thread(target=sync, args=(list(symbols), dict(st)), name="minutes", daemon=True).start()
