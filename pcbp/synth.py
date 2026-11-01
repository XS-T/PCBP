"""Synthetic market generator for reproducible tests and offline tuning.

Generates regime-switching price series (trend / mean-reversion / noise)
with a seeded RNG so every test run sees identical data.
"""

from __future__ import annotations

import math

import numpy as np

from .features import Bar


def synthetic_bars(
    n: int = 600,
    seed: int = 42,
    start_price: float = 50_000.0,
    base_vol: float = 0.0015,
    trend_bias: float = 0.0,
    regime_len: int = 80,
    interval_seconds: float = 60.0,
    start_ts: float = 1_700_000_000.0,
) -> list[Bar]:
    """Regime-switching random walk with learnable structure.

    Alternating regimes give the online model something real to learn:
      - trending regime: drift + bias
      - mean-reverting regime: OU pull toward a moving anchor
      - noisy regime: pure random walk (should teach humility)
    """
    rng = np.random.default_rng(seed)
    bars: list[Bar] = []
    price = start_price
    anchor = start_price
    t = start_ts
    for i in range(n):
        regime = (i // regime_len) % 3
        noise = rng.normal(0.0, base_vol)
        if regime == 0:  # trending
            ret = trend_bias + noise * 0.8
            anchor = price
        elif regime == 1:  # mean reverting
            pull = 0.05 * math.log(anchor / max(price, 1e-9))
            ret = pull + noise * 0.9
        else:  # noisy
            ret = noise * 1.2
            anchor = price
        price = max(price * math.exp(ret), 1e-6)
        o = price * math.exp(-noise / 2)
        h = max(price, o) * (1 + abs(rng.normal(0, 0.0004)))
        l = min(price, o) * (1 - abs(rng.normal(0, 0.0004)))
        v = float(max(rng.lognormal(10, 0.5), 1.0))
        bars.append(Bar(ts=t, open=o, high=h, low=l, close=price, volume=v))
        t += interval_seconds
    return bars
