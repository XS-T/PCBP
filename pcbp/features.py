"""Feature engineering from OHLCV bars.

Turns raw bars into a fixed-size numeric feature vector suitable for
online linear models. All features are scale-free (returns/log-ratios)
so the model transfers across price levels.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Bar:
    ts: float  # epoch seconds
    open: float
    high: float
    low: float
    close: float
    volume: float

    @classmethod
    def from_dict(cls, d: dict) -> "Bar":
        def _req(key: str, alt: str) -> float:
            return float(d[key] if key in d else d[alt])

        def _opt(key: str, alt: str, default: float) -> float:
            v = d.get(key, d.get(alt, default))
            return float(v if v is not None else default)

        bar = cls(
            ts=_opt("t", "ts", 0.0),
            open=_req("o", "open"),
            high=_req("h", "high"),
            low=_req("l", "low"),
            close=_req("c", "close"),
            volume=_opt("v", "volume", 0.0) or 0.0,
        )
        # F2 fix: a single NaN/Inf field (bad feed tick, corrupt file)
        # must never enter the pipeline — it poisons the model weights,
        # force-liquidates positions at NaN prices and disables the
        # drawdown kill switch (NaN comparisons are always False).
        if not (
            math.isfinite(bar.ts)
            and math.isfinite(bar.open)
            and math.isfinite(bar.high)
            and math.isfinite(bar.low)
            and math.isfinite(bar.close)
            and math.isfinite(bar.volume)
        ):
            raise ValueError(
                f"non-finite bar fields rejected: t={bar.ts} o={bar.open} "
                f"h={bar.high} l={bar.low} c={bar.close} v={bar.volume}"
            )
        return bar


def _safe(x: float) -> float:
    if not math.isfinite(x):
        return 0.0
    return float(np.clip(x, -50.0, 50.0))


def returns(closes: list[float] | np.ndarray) -> np.ndarray:
    c = np.asarray(closes, dtype=float)
    if len(c) < 2:
        return np.zeros(0)
    out = np.diff(np.log(np.maximum(c, 1e-12)))
    return out


def build_features(bars: list[Bar], warmup: int = 30) -> np.ndarray | None:
    """Build the feature vector from the most recent bars.

    Returns None when there is not enough history (`warmup` bars).
    Features (per bar, roughly scale-free):
      0  last return
      1  mean return (5)
      2  mean return (10)
      3  return std (10)          (volatility)
      4  return z-score (10)      (mean-reversion signal)
      5  momentum (close/close[-5]-1)
      6  momentum (close/close[-20]-1)
      7  high-low range / close
      8  close position in bar range
      9  volume z-score (20)
      10 autocorrelation lag-1 (20 window)
      11 RSI(14) normalized to [-1, 1]
    """
    if len(bars) < warmup:
        return None
    closes = np.array([b.close for b in bars], dtype=float)
    vols = np.array([b.volume for b in bars], dtype=float)
    highs = np.array([b.high for b in bars], dtype=float)
    lows = np.array([b.low for b in bars], dtype=float)

    r = returns(closes)
    feats: list[float] = []

    feats.append(_safe(r[-1]))
    feats.append(_safe(float(np.mean(r[-5:]))))
    feats.append(_safe(float(np.mean(r[-10:]))))
    feats.append(_safe(float(np.std(r[-10:]))))
    mu, sd = float(np.mean(r[-10:])), float(np.std(r[-10:]) + 1e-9)
    feats.append(_safe((r[-1] - mu) / sd))
    feats.append(_safe(math.log(closes[-1] / max(closes[-6], 1e-12))))
    feats.append(_safe(math.log(closes[-1] / max(closes[-21], 1e-12))))
    rng = max(highs[-1] - lows[-1], 1e-12)
    feats.append(_safe(rng / max(closes[-1], 1e-12)))
    pos = (closes[-1] - lows[-1]) / rng if rng > 0 else 0.5
    feats.append(_safe((pos - 0.5) * 2.0))
    vmu, vsd = float(np.mean(vols[-20:])), float(np.std(vols[-20:]) + 1e-9)
    feats.append(_safe((vols[-1] - vmu) / vsd))
    if len(r) >= 21:
        a, b = r[-20:-1], r[-19:]
        denom = float(np.std(a) * np.std(b)) + 1e-12
        feats.append(_safe(float(np.mean((a - a.mean()) * (b - b.mean())) / denom)))
    else:
        feats.append(0.0)
    feats.append(_safe(rsi_normalized(closes, 14)))

    vec = np.array(feats, dtype=float)
    if not np.all(np.isfinite(vec)):
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec


def rsi_normalized(closes: np.ndarray, period: int = 14) -> float:
    """RSI mapped from [0,100] to [-1,1]."""
    if len(closes) < period + 1:
        return 0.0
    deltas = np.diff(closes[-(period + 1):])
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = float(np.mean(gains))
    avg_loss = float(np.mean(losses))
    if avg_loss < 1e-12:
        return 1.0 if avg_gain > 0 else 0.0
    rs = avg_gain / avg_loss
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return (rsi - 50.0) / 50.0


FEATURE_DIM = 12
