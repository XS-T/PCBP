"""PCBP's multi-timeframe view: 5m, 15m, 1h, 4h and 1d candles from its own bars, no peeking, safe migration."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pcbp.bench import run_benchmark
from pcbp.config import BotConfig
from pcbp.engine import TradingEngine
from pcbp.features import FEATURE_DIM
from pcbp.memory import Memory
from pcbp.model import OnlineModel
from pcbp.mtf import MTF_DIM, NAMES, TIMEFRAMES, MultiTimeframe, candle_features
from pcbp.neural import NeuralOnlineModel
from pcbp.paper import PaperBroker


def _minutes(n, t0=1_700_006_400, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    o = np.r_[100.0, c[:-1]]
    return [(t0 + 60 * i, o[i], max(o[i], c[i]) * 1.0005, min(o[i], c[i]) * 0.9995, c[i], 1 + (i % 7)) for i in range(n)]


def test_candles_close_only_when_their_last_minute_is_in():
    v = MultiTimeframe()
    bars = _minutes(14)  # 14 minutes: two complete 5-minute candles, one in progress
    for b in bars:
        v.add_bar(*b)
    five = v.closed["5m"]
    assert len(five) == 2 and v.partial["5m"] is not None
    assert five[0][1] == bars[0][1] and five[0][4] == bars[4][4], "open of the first minute, close of the fifth"
    assert five[0][2] == max(b[2] for b in bars[:5]) and five[0][5] == sum(b[5] for b in bars[:5])
    # at the decision after minute 14 (t0 + 14*60), only candles that ended by then count
    feats = v.features(bars[-1][0] + 60)
    assert feats.shape == (MTF_DIM,)
    want = candle_features(*[np.array([r[i] for r in five]) for i in range(1, 6)])
    assert np.allclose(feats[:len(NAMES)], want)


def test_restart_never_counts_a_bar_twice():
    bars = _minutes(200)
    a = MultiTimeframe()
    for b in bars:
        a.add_bar(*b)
    b2 = MultiTimeframe.from_dict(json.loads(json.dumps(a.to_dict())))
    for b in bars[-50:]:  # the saved window replayed after a restart
        b2.add_bar(*b)
    assert b2.closed == a.closed and b2.partial == a.partial
    assert np.allclose(b2.features(bars[-1][0] + 60), a.features(bars[-1][0] + 60))


def test_seeding_and_stale_sizes():
    v = MultiTimeframe()
    day = 86400
    t0 = 1_700_006_400 - 1_700_006_400 % day
    rng = np.random.default_rng(1)
    days = [{"t": t0 - (30 - i) * day, "o": 100 + i, "h": 102 + i, "l": 99 + i, "c": 101 + i + rng.normal(), "v": 5}
            for i in range(30)]
    assert v.seed("1d", days) == 30
    f = v.features(t0 + 3600)
    i = list(TIMEFRAMES).index("1d") * len(NAMES)
    assert f[i + 2] != 0.0, "30 seeded days: the 16-day move is known straight away"
    assert np.all(v.features(t0 + 10 * day)[i:i + len(NAMES)] == 0.0), "days-old view: no opinion"


def test_existing_models_gain_the_inputs_without_changing_a_prediction(tmp_path):
    rng = np.random.default_rng(0)
    old = NeuralOnlineModel(seed=1)
    X = rng.normal(size=(400, FEATURE_DIM))
    for x in X:
        old.update(x, float(0.002 * np.tanh(x[0] * x[1]) + rng.normal(0, 0.001)))
    mem = Memory(tmp_path, "BTC/USD")
    mem.save_model(old)
    original = mem.checkpoint_path().read_text()
    m = mem.load_model("neural", (16, 8), FEATURE_DIM + MTF_DIM)
    assert m.n_features == FEATURE_DIM + MTF_DIM and m.n_linear == FEATURE_DIM
    for x in X[:30]:
        assert m.predict(np.r_[x, rng.normal(size=MTF_DIM)]) == pytest.approx(old.predict(x), abs=1e-12), \
            "new inputs start at zero weight"
    backups = list(mem.backup_dir().glob("*inputs-before*"))
    assert len(backups) == 1 and backups[0].read_text() == original
    assert any(e.get("type") == "model_inputs_added" for e in mem.read_journal(50))
    assert mem.load_model("neural", (16, 8), FEATURE_DIM + MTF_DIM).n_features == FEATURE_DIM + MTF_DIM
    assert len(list(mem.backup_dir().glob("*inputs-before*"))) == 1, "only once"


def test_the_view_feeds_the_network_not_the_linear_path():
    m = NeuralOnlineModel(n_features=FEATURE_DIM + MTF_DIM)
    m.n_linear = FEATURE_DIM
    rng = np.random.default_rng(2)
    for x in rng.normal(size=(500, FEATURE_DIM + MTF_DIM)):
        m.update(x, float(0.003 * np.sign(x[FEATURE_DIM + 1])))
    assert np.all(m.w[FEATURE_DIM:] == 0.0)
    assert np.abs(m.W[0][FEATURE_DIM:]).sum() > 0, "the network learns from the view"
    lin = OnlineModel(n_features=FEATURE_DIM + MTF_DIM)
    lin.n_linear = FEATURE_DIM
    lin.update(np.ones(FEATURE_DIM + MTF_DIM), 0.01)
    assert np.all(lin.w[FEATURE_DIM:] == 0.0)


def test_engine_uses_the_view_and_restarts_cleanly(tmp_path):
    from pcbp.synth import synthetic_bars
    cfg = BotConfig(symbols=["BTC/USD"], data_dir=str(tmp_path))
    eng, broker = TradingEngine(cfg, PaperBroker()), PaperBroker()
    bars = list(synthetic_bars(n=400, seed=4))
    for b in bars[:300]:
        eng.broker.mark_price("BTC/USD", b.close)
        eng.on_bar("BTC/USD", b)
    assert eng.models["BTC/USD"].n_features == FEATURE_DIM + MTF_DIM
    assert len(eng.pending[-1].features) == FEATURE_DIM + MTF_DIM
    n = eng.models["BTC/USD"].stats.n_updates
    eng2 = TradingEngine(cfg, PaperBroker())
    assert len(eng2.pending) > 0, "saved predictions with the view are restored"
    for b in bars[300:320]:
        eng2.broker.mark_price("BTC/USD", b.close)
        eng2.on_bar("BTC/USD", b)
    assert eng2.models["BTC/USD"].stats.n_updates > n
    off = TradingEngine(BotConfig(symbols=["ETH/USD"], data_dir=str(tmp_path / "off"), multi_timeframe=False), broker)
    assert off.models["ETH/USD"].n_features == FEATURE_DIM


def test_the_view_improves_direction_accuracy_on_the_benchmark():
    on = run_benchmark(n_bars=2000, seeds=[11])
    off = run_benchmark(n_bars=2000, seeds=[11], config_overrides={"multi_timeframe": False})
    assert on.mean_accuracy > off.mean_accuracy + 0.02, (on.mean_accuracy, off.mean_accuracy)
