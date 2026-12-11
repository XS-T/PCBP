"""Multi-timeframe view for PCBP: alongside its 1-minute features, every prediction sees the same market on 5m, 15m,
1h, 4h and 1d candles.

The candles are built from PCBP's own 1-minute bars as they arrive (and, when online, seeded at start from Alpaca's
5Min/15Min/1Hour/4Hour/1Day bars so the slow sizes don't need weeks to warm up). For each size the same eight
measurements as the Predictions Bot's view are taken, over the last 120 closed candles:

    r1, r4, r16      log return over the last 1 / 4 / 16 candles
    vol16            std of the last 16 log returns
    rsi14            Wilder RSI(14), 0..1
    ema20_d          close / EMA(20) - 1
    range_pos20      where the close sits in the last 20 candles' high-low range, 0..1
    vol_z            z-score of log(1 + volume) against the last 20 candles

No peeking: at a decision made when the 1-minute bar starting at `ts` closes (time ts + 60), a candle of size S
starting at `b` counts only if b + S <= ts + 60. Until a size has enough closed candles its numbers are 0.

The Predictions Bot reproduces these numbers exactly to read PCBP's models (app/pcbp_compat.py there), so any
change here must be mirrored there.
"""

from __future__ import annotations

import math

import numpy as np

TIMEFRAMES = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
NAMES = ["r1", "r4", "r16", "vol16", "rsi14", "ema20_d", "range_pos20", "vol_z"]
MTF_DIM = len(TIMEFRAMES) * len(NAMES)
KEEP = 120  # closed candles kept (and used) per size
BASE_SECONDS = 60


def _clip(x: float) -> float:
    return float(np.clip(x, -50.0, 50.0)) if math.isfinite(x) else 0.0


def candle_features(o: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray, v: np.ndarray) -> list[float]:
    """The eight numbers for one size from its last (up to KEEP) closed candles, oldest first."""
    n = len(c)
    out = [0.0] * len(NAMES)
    if n < 2:
        return out
    lc = np.log(np.maximum(c, 1e-12))
    lr = np.diff(lc)
    out[0] = _clip(lc[-1] - lc[-2])
    if n > 4:
        out[1] = _clip(lc[-1] - lc[-5])
    if n > 16:
        out[2] = _clip(lc[-1] - lc[-17])
        out[3] = _clip(float(np.std(lr[-16:], ddof=1)))
    if n > 15:  # Wilder RSI over the kept candles
        up = dn = 0.0
        a = 1.0 / 14
        first = True
        for d in lr:
            u, w = max(d, 0.0), max(-d, 0.0)
            if first:
                up, dn, first = u, w, False
            else:
                up, dn = up + a * (u - up), dn + a * (w - dn)
        out[4] = 0.5 if dn <= 0 and up <= 0 else (1.0 if dn <= 0 else _clip(1 - 1 / (1 + up / dn)))
    if n >= 20:
        ema = c[0]
        k = 2.0 / 21
        for x in c[1:]:
            ema = ema + k * (x - ema)
        out[5] = _clip(c[-1] / ema - 1)
        hi, low = float(np.max(h[-20:])), float(np.min(lo[-20:]))
        out[6] = _clip((c[-1] - low) / (hi - low)) if hi > low else 0.5
        lv = np.log1p(np.maximum(v[-20:], 0.0))
        sd = float(np.std(lv, ddof=1))
        out[7] = _clip((lv[-1] - lv.mean()) / sd) if sd > 0 else 0.0
    return out


class MultiTimeframe:
    """Closed candles of every size for one coin, built incrementally from 1-minute bars."""

    def __init__(self, base_seconds: float = BASE_SECONDS) -> None:
        self.base = float(base_seconds)  # PCBP's own bar size (1 minute by default)
        self.closed: dict[str, list[list[float]]] = {tf: [] for tf in TIMEFRAMES}  # [start, o, h, l, c, v]
        self.partial: dict[str, list[float] | None] = {tf: None for tf in TIMEFRAMES}
        self.last_ts = -math.inf  # newest bar added (a bar is never counted twice, e.g. after a restart)

    def add_bar(self, ts: float, o: float, h: float, lo: float, c: float, v: float) -> None:
        if ts <= self.last_ts:
            return
        self.last_ts = ts
        for tf, sec in TIMEFRAMES.items():
            start = float(int(ts // sec) * sec)
            p = self.partial[tf]
            if p is not None and p[0] != start:
                self._close(tf, p)
                p = None
            if p is None:
                if self.closed[tf] and start <= self.closed[tf][-1][0]:
                    continue  # already have this candle (seeded from Alpaca, or a replayed bar)
                self.partial[tf] = [start, o, h, lo, c, v]
            else:
                p[2], p[3], p[4], p[5] = max(p[2], h), min(p[3], lo), c, p[5] + v
            if ts + self.base >= start + sec:  # its last bar just arrived
                self._close(tf, self.partial[tf])
                self.partial[tf] = None

    def _close(self, tf: str, p: list[float]) -> None:
        lst = self.closed[tf]
        if lst and p[0] <= lst[-1][0]:
            return
        lst.append(list(p))
        if len(lst) > KEEP:
            del lst[: len(lst) - KEEP]

    def seed(self, tf: str, candles: list[dict]) -> int:
        """Closed candles of one size from Alpaca (dicts with t/ts, o, h, l, c, v), oldest first."""
        sec = TIMEFRAMES[tf]
        rows = []
        for d in candles:
            try:
                start = float(d.get("ts", d.get("t")))
                row = [start, float(d["o"] if "o" in d else d["open"]), float(d["h"] if "h" in d else d["high"]),
                       float(d["l"] if "l" in d else d["low"]), float(d["c"] if "c" in d else d["close"]),
                       float(d.get("v", d.get("volume", 0.0)) or 0.0)]
            except (KeyError, TypeError, ValueError):
                continue
            if all(math.isfinite(x) for x in row) and start % sec == 0:
                rows.append(row)
        rows.sort(key=lambda r: r[0])
        have = {r[0] for r in self.closed[tf]}
        merged = sorted(self.closed[tf] + [r for r in rows if r[0] not in have], key=lambda r: r[0])
        self.closed[tf] = merged[-KEEP:]
        return len(rows)

    def features(self, decision_ts: float) -> np.ndarray:
        """The 40 numbers as of `decision_ts` (closed candles only)."""
        out: list[float] = []
        for tf, sec in TIMEFRAMES.items():
            rows = [r for r in self.closed[tf] if r[0] + sec <= decision_ts]
            if rows and decision_ts - (rows[-1][0] + sec) > 3 * sec:
                rows = []  # stale (data gap): no opinion from this size
            a = np.asarray(rows[-KEEP:], dtype=float) if rows else np.zeros((0, 6))
            out.extend(candle_features(a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5]) if len(a)
                       else [0.0] * len(NAMES))
        return np.asarray(out, dtype=float)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"closed": self.closed, "partial": self.partial,
                "last_ts": self.last_ts if math.isfinite(self.last_ts) else None}

    @classmethod
    def from_dict(cls, d: dict, base_seconds: float = BASE_SECONDS) -> "MultiTimeframe":
        m = cls(base_seconds)
        if not isinstance(d, dict):
            return m
        for tf in TIMEFRAMES:
            rows = (d.get("closed") or {}).get(tf) or []
            good = [list(map(float, r)) for r in rows
                    if isinstance(r, list) and len(r) == 6 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in r)]
            m.closed[tf] = sorted(good, key=lambda r: r[0])[-KEEP:]
            p = (d.get("partial") or {}).get(tf)
            if isinstance(p, list) and len(p) == 6 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in p):
                m.partial[tf] = list(map(float, p))
        lt = d.get("last_ts")
        if isinstance(lt, (int, float)) and math.isfinite(lt):
            m.last_ts = float(lt)
        return m
