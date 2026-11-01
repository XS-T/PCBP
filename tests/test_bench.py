"""Tests: v3 rolling-window accuracy + benchmark/regime-shift harness."""

from __future__ import annotations

import json
from collections import deque

import numpy as np

from pcbp.model import OnlineModel
from pcbp.bench import (
    BenchResult,
    SeedResult,
    format_bench,
    format_shift,
    run_benchmark,
    run_regime_shift,
)
from pcbp.cli import main as cli_main


# ---------------------------------------------------------------------
# model v3: true bounded rolling window
# ---------------------------------------------------------------------

def _train(m: OnlineModel, xs, ys) -> None:
    for x, y in zip(xs, ys):
        m.update(np.asarray(x, dtype=float), float(y))


def test_rolling_window_tracks_recent_outcomes_exactly():
    """Rolling accuracy must reflect ONLY the last `rolling_window` outcomes."""
    m = OnlineModel(seed=3)
    rng = np.random.default_rng(3)
    xs = rng.normal(size=(250, 12))
    ys = xs[:, 0] * 0.5  # learnable throughout
    _train(m, xs, ys)
    assert m.stats.recent_total == 200
    assert all(v in (0, 1) for v in m.stats.recent_outcomes)
    assert len(m.stats.recent_outcomes) == 200


def test_rolling_accuracy_can_fall_below_coin_flip():
    """v2 bug regression: the old proportional-decay counters could never
    drop below ~50.25% (round(c*200/201) == c for c <= 100), so the rolling
    'window' was effectively an all-time average. v3 must reflect reality."""
    m = OnlineModel(seed=4)
    rng = np.random.default_rng(4)
    xs = rng.normal(size=(400, 12))
    # learn a clean pattern: rolling accuracy goes high
    _train(m, xs[:200], xs[:200, 0] * 0.5)
    assert m.stats.rolling_accuracy > 0.70
    # then a full window of pure-noise outcomes: the model cannot beat
    # chance there, and the window must be allowed to show it
    _train(m, xs[200:], rng.normal(size=200) * 0.01)
    assert m.stats.recent_total == 200
    assert m.stats.rolling_accuracy < 0.50


def test_self_tune_engages_on_hostile_window():
    """The acc<0.45 self-tune branch must be reachable from window state
    (it was dead code in v2 because rolling accuracy never fell that low).
    For a decayed lr it must re-energise, never freeze."""
    m = OnlineModel(seed=5)
    base_l2 = m.l2_reg
    # simulate a decayed lr (long-lived model) and a hostile window
    m.lr = 0.0005
    m.stats.recent_outcomes = deque([0] * 20 + [1] * 5)
    assert m.stats.rolling_accuracy == 0.2
    m._self_tune()
    assert m.l2_reg > base_l2  # regularisation widened toward stability
    assert m.lr > 0.0005 * 1.4  # learning rate re-energised for adaptation


def test_lr_never_decays_below_floor():
    """lr_decay must not starve long-lived models: after thousands of
    updates lr rests on lr_floor, not at 1e-5 (which froze adaptation
    after regime shifts in long runs)."""
    m = OnlineModel(seed=8, learning_rate=0.02, lr_decay=0.9995, lr_floor=0.002)
    rng = np.random.default_rng(8)
    for _ in range(8000):
        m.update(rng.normal(size=12), float(rng.normal() * 0.01))
    assert m.lr >= 0.002  # never below the floor
    assert m.lr >= 0.0025  # and actually resting at/above it, not at 1e-5


def test_self_tune_gentle_backoff_between_45_and_50():
    """0.45 <= acc < 0.50 is noise-dominated: l2 rises gently, lr eases off
    but stays on its floor (never freezes)."""
    m = OnlineModel(seed=9)
    l2_0, lr_0 = m.l2_reg, m.lr
    m.stats.recent_outcomes = deque([0] * 13 + [1] * 12)  # 48% rolling
    m._self_tune()
    assert m.l2_reg > l2_0
    assert m.lr <= lr_0
    assert m.lr >= m.lr_floor


def test_v3_checkpoint_roundtrip_preserves_window():
    m = OnlineModel(seed=6)
    rng = np.random.default_rng(6)
    ys = rng.normal(size=250) * 0.01
    _train(m, rng.normal(size=(250, 12)), ys)
    d = json.loads(json.dumps(m.to_dict()))
    assert d["version"] == 3
    assert "recent_outcomes" in d["stats"]
    m2 = OnlineModel.from_dict(d)
    assert m2.stats.recent_total == m.stats.recent_total
    assert m2.stats.rolling_accuracy == m.stats.rolling_accuracy
    assert list(m2.stats.recent_outcomes) == list(m.stats.recent_outcomes)


def test_v2_checkpoint_migrates_without_crash():
    """v2 checkpoints (recent_correct/recent_total counters) must still load."""
    m = OnlineModel(seed=7)
    rng = np.random.default_rng(7)
    ys = rng.normal(size=150) * 0.01
    _train(m, rng.normal(size=(150, 12)), ys)
    d = m.to_dict()
    # simulate a v2 checkpoint
    d["version"] = 2
    d["stats"]["recent_correct"] = 80
    d["stats"]["recent_total"] = 120
    del d["stats"]["recent_outcomes"]
    m2 = OnlineModel.from_dict(d)
    # window reconstructed from lifetime hit-rate, bounded to rolling_window
    assert m2.stats.recent_total <= m2.stats.rolling_window
    assert 0.0 <= m2.stats.rolling_accuracy <= 1.0


# ---------------------------------------------------------------------
# bench harness
# ---------------------------------------------------------------------

def test_benchmark_isolated_and_deterministic():
    a = run_benchmark(n_bars=300, seeds=[11])
    b = run_benchmark(n_bars=300, seeds=[11])
    assert a.mean_accuracy == b.mean_accuracy  # determinism
    assert a.seeds[0].n_outcomes > 0
    assert a.seeds[0].bars == 300


def test_benchmark_runs_are_isolated():
    """Two seeds in one call must not share memory (the old contamination bug)."""
    res = run_benchmark(n_bars=300, seeds=[11, 22])
    # both seeds produce outcomes — no silent zero-trade contamination
    assert all(r.n_outcomes > 0 for r in res.seeds)
    # and re-running seed 11 alone matches its number from the multi-run
    solo = run_benchmark(n_bars=300, seeds=[11])
    assert solo.seeds[0].n_outcomes == next(
        r.n_outcomes for r in res.seeds if r.seed == 11
    )


def test_regime_shift_result_fields():
    r = run_regime_shift(seed=7, pre_bars=300, post_bars=300)
    assert 0.0 <= r.pre_shift_accuracy <= 1.0
    assert 0.0 <= r.post_shift_accuracy <= 1.0
    assert r.survived_kill_switch in (True, False)
    assert r.post_shift_rolling_min <= 1.0


def test_format_bench_renders():
    res = BenchResult(
        label="x",
        seeds=[SeedResult(
            seed=1, bars=10, directional_accuracy=0.6, rolling_accuracy=0.6,
            n_outcomes=10, trades=2, vetoed=0, learning_updates=10,
            final_equity=100_000.0, return_pct=0.0,
        )],
    )
    out = format_bench(res)
    assert "mean acc 60.00%" in out
    out2 = format_shift(run_regime_shift(seed=7, pre_bars=200, post_bars=200))
    assert "recovery" in out2


def test_cli_bench_runs(capsys):
    code = cli_main(["bench", "--bars", "200", "--seeds", "11", "--json"])
    out = capsys.readouterr().out
    assert code == 0
    assert "mean acc" in out
    assert '"mean_directional_accuracy"' in out


def test_cli_bench_shift_gate_fails_below_coin_flip(capsys, monkeypatch):
    """CLI must exit 1 when post-shift accuracy drops to coin flip or worse."""
    import pcbp.bench as bench
    import pcbp.cli as cli

    class FakeResult:
        post_shift_accuracy = 0.49

        def __init__(self):
            self.__dict__.update(
                label="fake", seed=1, pre_shift_accuracy=0.6,
                pre_shift_rolling=0.6, post_shift_rolling_min=0.4,
                post_shift_rolling_at_end=0.49, bars_to_recover=-1,
                trades=0, survived_kill_switch=True,
            )

    monkeypatch.setattr(bench, "run_regime_shift", lambda **kw: FakeResult())
    # cli imports inside _cmd_bench, so patch works via module attribute
    code = cli_main(["bench", "--bars", "100", "--seeds", "1", "--shift-only"])
    out = capsys.readouterr().out
    assert code == 1
    assert "FAIL" in out


def test_engine_persist_interval_still_writes(tmp_path):
    """persist_interval reduces fsync load but memory must still be written
    periodically; default (1) writes every bar — restart-continuity tests
    in test_loop.py already pin that path."""
    from pcbp.engine import TradingEngine
    from pcbp.paper import PaperBroker
    from pcbp.config import BotConfig
    from pcbp.memory import Memory
    from pcbp.synth import synthetic_bars

    cfg = BotConfig.load(None, overrides={
        "data_dir": str(tmp_path), "symbols": ["T/USD"],
    })
    broker = PaperBroker()
    eng = TradingEngine(cfg, broker, persist_interval=10)
    for bar in synthetic_bars(n=120, seed=9):
        broker.mark_price("T/USD", bar.close)
        eng.on_bar("T/USD", bar)
    mem = Memory(tmp_path, "T/USD")
    # with interval=10 and 120 bars, the last write happened at bar 120
    assert mem.load_model() is not None
    assert len(mem.load_window()) > 0
