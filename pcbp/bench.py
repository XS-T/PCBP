"""Reproducible benchmark + regime-shift stress harness.

Every accuracy claim about PCBP comes through here so numbers are:
- isolated: each run gets a fresh temp data_dir (no cross-seed memory
  contamination — the bug that once produced fake "0 trades" readings)
- deterministic: fixed seeds, no wall-clock dependence
- multi-seed: mean + stdev across independent cold starts

Two studies:
- ``run_benchmark``: N seeds on the standard regime-switching series.
  Answers "how accurate is the bot, honestly, over longer runs?"
- ``run_regime_shift``: train on one character, flip the world, measure
  how fast rolling accuracy recovers and whether it stays above coin
  flip. Answers "does the bot survive the market changing character?"
"""

from __future__ import annotations

import math
import statistics
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import BotConfig
from .engine import TradingEngine
from .features import Bar
from .paper import PaperBroker
from .synth import synthetic_bars


@dataclass
class SeedResult:
    seed: int
    bars: int
    directional_accuracy: float
    rolling_accuracy: float
    n_outcomes: int
    trades: int
    vetoed: int
    learning_updates: int
    final_equity: float
    return_pct: float


@dataclass
class BenchResult:
    label: str
    seeds: list[SeedResult] = field(default_factory=list)

    @property
    def mean_accuracy(self) -> float:
        return statistics.fmean(r.directional_accuracy for r in self.seeds)

    @property
    def stdev_accuracy(self) -> float:
        if len(self.seeds) < 2:
            return 0.0
        return statistics.stdev(r.directional_accuracy for r in self.seeds)

    @property
    def mean_trades(self) -> float:
        return statistics.fmean(r.trades for r in self.seeds)

    @property
    def mean_return_pct(self) -> float:
        return statistics.fmean(r.return_pct for r in self.seeds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "n_seeds": len(self.seeds),
            "mean_directional_accuracy": round(self.mean_accuracy, 4),
            "stdev_accuracy": round(self.stdev_accuracy, 4),
            "mean_trades": round(self.mean_trades, 1),
            "mean_return_pct": round(self.mean_return_pct, 3),
            "per_seed": [
                {
                    "seed": r.seed,
                    "bars": r.bars,
                    "directional_accuracy": round(r.directional_accuracy, 4),
                    "rolling_accuracy": round(r.rolling_accuracy, 4),
                    "n_outcomes": r.n_outcomes,
                    "trades": r.trades,
                    "vetoed": r.vetoed,
                    "learning_updates": r.learning_updates,
                    "final_equity": round(r.final_equity, 2),
                    "return_pct": round(r.return_pct, 3),
                }
                for r in self.seeds
            ],
        }


def _run_one(
    seed: int,
    bars: list[Bar],
    config_overrides: dict[str, Any] | None = None,
    data_dir: str | Path | None = None,
) -> SeedResult:
    """Cold-start engine on `bars` in a fully isolated data_dir."""
    tmp: tempfile.TemporaryDirectory | None = None
    if data_dir is None:
        tmp = tempfile.TemporaryDirectory(prefix=f"pcbp-bench-{seed}-")
        data_dir = tmp.name
    try:
        overrides = {"data_dir": str(data_dir), "symbols": ["BENCH/USD"]}
        if config_overrides:
            overrides.update(config_overrides)
        cfg = BotConfig.load(None, overrides=overrides)
        broker = PaperBroker(starting_cash=100_000.0)
        engine = TradingEngine(cfg, broker, persist_interval=10_000)
        for bar in bars:
            broker.mark_price("BENCH/USD", bar.close)
            engine.on_bar("BENCH/USD", bar)
        acct = broker.get_account()
        rep = engine.accuracy_report()["per_symbol"]["BENCH/USD"]
        stats = engine.models["BENCH/USD"].stats
        n = stats.directional_hits + stats.directional_misses
        return SeedResult(
            seed=seed,
            bars=len(bars),
            directional_accuracy=rep["directional_accuracy"],
            rolling_accuracy=stats.rolling_accuracy if n else 0.0,
            n_outcomes=n,
            trades=engine.stats.trades,
            vetoed=engine.stats.vetoed,
            learning_updates=engine.stats.learning_updates,
            final_equity=acct.equity,
            return_pct=(acct.equity / 100_000.0 - 1.0) * 100.0,
        )
    finally:
        if tmp is not None:
            tmp.cleanup()


def run_benchmark(
    n_bars: int = 4_000,
    seeds: list[int] | None = None,
    config_overrides: dict[str, Any] | None = None,
) -> BenchResult:
    """Standard multi-seed accuracy benchmark (isolated cold starts)."""
    if seeds is None:
        seeds = [101, 202, 303, 404, 505]
    res = BenchResult(label=f"benchmark bars={n_bars}")
    for s in seeds:
        bars = synthetic_bars(n=n_bars, seed=s)
        res.seeds.append(_run_one(s, bars, config_overrides))
    return res


# ---------------------------------------------------------------------
# regime-shift stress
# ---------------------------------------------------------------------

@dataclass
class RegimeShiftResult:
    label: str
    seed: int
    pre_shift_accuracy: float          # lifetime accuracy at the shift point
    pre_shift_rolling: float
    post_shift_rolling_min: float      # worst rolling accuracy after shift
    post_shift_rolling_at_end: float
    bars_to_recover: int               # bars from shift until rolling recovers >= 50% after a real dip below (0 = never dipped; -1 = dipped, never recovered)
    post_shift_accuracy: float         # accuracy measured on post-shift bars only
    trades: int
    survived_kill_switch: bool


def _rolling_track(engine: TradingEngine, symbol: str) -> list[float]:
    """Rolling-accuracy history sampled at every self-tune tick."""
    return list(engine.models[symbol].stats.accuracy_history)


def run_regime_shift(
    seed: int = 7,
    pre_bars: int = 3_000,
    post_bars: int = 3_000,
    shift_at_frac: float = 0.5,
    config_overrides: dict[str, Any] | None = None,
) -> RegimeShiftResult:
    """Train on regime A, then flip the market character for regime B.

    The synthetic generator cycles trending/mean-reverting/noisy every
    ``regime_len`` bars. To build a genuine character flip we generate two
    independent series with different regime lengths and volatilities and
    splice them: series A (calm, slow regimes) then series B (violent,
    fast regimes, different seed stream). The splice point is the shift.

    Measures:
    - rolling accuracy before the shift (the model's comfort level)
    - worst rolling accuracy after the shift (how deep it dips)
    - bars until rolling accuracy recovers to >= 50% (adaptation speed)
    - accuracy on post-shift predictions only (does it actually re-learn)
    """
    with tempfile.TemporaryDirectory(prefix=f"pcbp-shift-{seed}-") as tmp:
        overrides = {"data_dir": tmp, "symbols": ["BENCH/USD"]}
        if config_overrides:
            overrides.update(config_overrides)
        cfg = BotConfig.load(None, overrides=overrides)
        broker = PaperBroker(starting_cash=100_000.0)
        engine = TradingEngine(cfg, broker, persist_interval=10_000)
        sym = "BENCH/USD"

        # phase A: calm, slow-cycling regimes
        a_bars = synthetic_bars(n=pre_bars, seed=seed, regime_len=120, base_vol=0.0010)
        # phase B: violent, fast-cycling, different character
        b_bars = synthetic_bars(
            n=post_bars, seed=seed + 9_999, regime_len=25, base_vol=0.0040,
            start_price=a_bars[-1].close,
            start_ts=a_bars[-1].ts + 60.0,
        )

        # --- phase A ---
        hits_a = misses_a = 0
        for bar in a_bars:
            broker.mark_price(sym, bar.close)
            st = engine.models[sym].stats
            h0, m0 = st.directional_hits, st.directional_misses
            engine.on_bar(sym, bar)
            hits_a += st.directional_hits - h0
            misses_a += st.directional_misses - m0
        st = engine.models[sym].stats
        pre_acc = hits_a / max(hits_a + misses_a, 1)
        pre_rolling = st.rolling_accuracy

        # --- phase B (the shift) ---
        rolling_history: list[float] = [st.rolling_accuracy]
        hits_b = misses_b = 0
        bar_idx = 0
        dipped_below: bool = False          # has rolling actually fallen < 50%?
        bars_to_recover: int | None = None  # bars from first dip below to return >= 50%
        for bar in b_bars:
            broker.mark_price(sym, bar.close)
            h0, m0 = st.directional_hits, st.directional_misses
            engine.on_bar(sym, bar)
            hits_b += st.directional_hits - h0
            misses_b += st.directional_misses - m0
            bar_idx += 1
            rolling_history.append(st.rolling_accuracy)
            if not dipped_below and st.rolling_accuracy < 0.50:
                dipped_below = True
            elif dipped_below and bars_to_recover is None and st.rolling_accuracy >= 0.50:
                bars_to_recover = bar_idx

        post_min = min(rolling_history)
        # count of outcomes seen during phase B for per-phase accuracy
        post_acc = hits_b / max(hits_b + misses_b, 1)
        # never dipped below coin flip: nothing to recover from
        if not dipped_below:
            bars_to_recover = 0

        return RegimeShiftResult(
            label=f"regime-shift seed={seed} pre={pre_bars} post={post_bars}",
            seed=seed,
            pre_shift_accuracy=round(pre_acc, 4),
            pre_shift_rolling=round(pre_rolling, 4),
            post_shift_rolling_min=round(post_min, 4),
            post_shift_rolling_at_end=round(rolling_history[-1], 4),
            bars_to_recover=bars_to_recover if bars_to_recover is not None else -1,
            post_shift_accuracy=round(post_acc, 4),
            trades=engine.stats.trades,
            survived_kill_switch=not engine.risk.state.kill_switch,
        )


def format_bench(result: BenchResult) -> str:
    lines = [
        f"[pcbp] {result.label}",
        f"  seeds: {len(result.seeds)} | mean acc {result.mean_accuracy:.2%} "
        f"(stdev {result.stdev_accuracy:.2%}) | mean trades {result.mean_trades:.0f} "
        f"| mean return {result.mean_return_pct:+.2f}%",
    ]
    for r in result.seeds:
        lines.append(
            f"  seed {r.seed}: acc {r.directional_accuracy:.2%} | rolling "
            f"{r.rolling_accuracy:.2%} | outcomes {r.n_outcomes} | trades {r.trades} "
            f"| return {r.return_pct:+.2f}%"
        )
    return "\n".join(lines)


def format_shift(r: RegimeShiftResult) -> str:
    rec = f"{r.bars_to_recover} bars" if r.bars_to_recover >= 0 else "not recovered"
    return (
        f"[pcbp] {r.label}\n"
        f"  pre-shift: acc {r.pre_shift_accuracy:.2%} (rolling {r.pre_shift_rolling:.2%})\n"
        f"  post-shift: acc {r.post_shift_accuracy:.2%} | worst rolling "
        f"{r.post_shift_rolling_min:.2%} | end rolling {r.post_shift_rolling_at_end:.2%}\n"
        f"  recovery: {rec} | trades {r.trades} | kill_switch_survived {r.survived_kill_switch}"
    )
