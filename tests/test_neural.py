"""The online neural network: learning, safety, checkpoints, and migrating existing linear models with a backup."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pcbp.bench import run_benchmark
from pcbp.config import BotConfig
from pcbp.memory import Memory
from pcbp.model import OnlineModel
from pcbp.neural import NeuralOnlineModel


def _trained_linear(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    m = OnlineModel(seed=1)
    X = rng.normal(size=(n, 12))
    y = 0.002 * X[:, 2] + rng.normal(0, 0.002, n)
    for x, t in zip(X, y):
        m.update(x, t)
    return m, X


def test_linear_model_migrates_exactly_and_keeps_its_track_record():
    lin, X = _trained_linear()
    nn = NeuralOnlineModel.from_linear(lin)
    assert all(nn.predict(x) == pytest.approx(lin.predict(x), abs=1e-15) for x in X[:100]), \
        "day one after migration: identical predictions"
    assert nn.stats.n_updates == lin.stats.n_updates and nn.lr == lin.lr and nn.l2_reg == lin.l2_reg
    assert list(nn.stats.recent_outcomes) == list(lin.stats.recent_outcomes)
    assert nn.migrated_from == "linear v3"


def test_network_learns_what_a_linear_model_cannot():
    rng = np.random.default_rng(3)
    n = 6000
    X = rng.normal(size=(n, 12))
    y = 0.004 * (np.abs(X[:, 0]) - 0.8) + rng.normal(0, 0.001, n)  # a curve: big moves either way, no linear signal
    lin, nn = OnlineModel(seed=1), NeuralOnlineModel(seed=1)
    for x, t in zip(X[:5000], y[:5000]):
        lin.update(x, t)
        nn.update(x, t)

    def acc(m):
        return np.mean([(m.predict(x) > 0) == (t > 0) for x, t in zip(X[5000:], y[5000:])])
    assert acc(lin) < 0.56, "a linear model can't see a curve"
    assert acc(nn) > acc(lin) + 0.10, "the network does"
    assert nn.network_share() > 0.2


def test_checkpoint_round_trip_and_bad_checkpoints_are_rejected():
    lin, X = _trained_linear()
    nn = NeuralOnlineModel.from_linear(lin)
    for x in X[:300]:
        nn.update(x, float(np.tanh(x[0] * x[1])) * 0.003)
    d = json.loads(json.dumps(nn.to_dict()))
    assert d["kind"] == "neural" and d["hidden"] == [16, 8]
    back = NeuralOnlineModel.from_dict(d)
    assert all(back.predict(x) == pytest.approx(nn.predict(x), abs=1e-12) for x in X[:50])
    bad = json.loads(json.dumps(d))
    bad["W"][0][0][0] = float("nan")
    with pytest.raises(ValueError):
        NeuralOnlineModel.from_dict(bad)
    short = {k: v for k, v in d.items() if k != "v"}
    with pytest.raises(ValueError):
        NeuralOnlineModel.from_dict(short)
    before = [W.copy() for W in nn.W]
    assert nn.update(np.full(12, np.nan), 0.01) is None and nn.update(X[0], float("inf")) is None
    assert all(np.array_equal(a, b) for a, b in zip(before, nn.W)), "poisoned ticks never touch the network"


def test_memory_backs_up_then_migrates_and_can_roll_back(tmp_path):
    lin, X = _trained_linear()
    mem = Memory(tmp_path, "BTC/USD")
    mem.save_model(lin)
    original = mem.checkpoint_path().read_text()

    nn = mem.load_model("neural")
    assert isinstance(nn, NeuralOnlineModel)
    backups = sorted(mem.backup_dir().glob("*.json"))
    assert len(backups) == 1 and "linear-before-neural" in backups[0].name
    assert backups[0].read_text() == original, "the backup is the untouched original"
    assert json.loads(mem.checkpoint_path().read_text())["kind"] == "neural", "migrated file written at once"
    assert nn.predict(X[0]) == pytest.approx(lin.predict(X[0]), abs=1e-15)
    ev = [e for e in mem.read_journal(50) if e.get("type") == "model_migrated"]
    assert ev and ev[-1]["from"] == "linear" and ev[-1]["to"] == "neural"

    again = mem.load_model("neural")  # already neural: no second backup
    assert isinstance(again, NeuralOnlineModel) and len(list(mem.backup_dir().glob("*.json"))) == 1

    back = mem.load_model("linear")  # roll back: keeps the linear path, backs up the neural file first
    assert type(back) is OnlineModel and np.allclose(back.w, nn.w)
    assert len(list(mem.backup_dir().glob("*neural-before-linear*.json"))) == 1


def test_engine_migrates_existing_models_on_start(tmp_path):
    from pcbp.engine import TradingEngine
    from pcbp.paper import PaperBroker
    lin, X = _trained_linear()
    cfg = BotConfig(data_dir=str(tmp_path), symbols=["BTC/USD"])
    Memory(tmp_path, "BTC/USD").save_model(lin)
    eng = TradingEngine(cfg, PaperBroker(10_000.0))
    m = eng.models["BTC/USD"]
    assert isinstance(m, NeuralOnlineModel) and m.stats.n_updates == lin.stats.n_updates
    assert list((tmp_path / "models" / "backup").glob("*.json"))


def test_config_validates_model_settings():
    assert BotConfig().model_type == "neural"
    assert BotConfig(model_type="LINEAR").model_type == "linear"
    assert BotConfig(model_type="transformer").model_type == "neural"
    assert BotConfig(nn_hidden=[0, 9999]).nn_hidden == [16, 8]
    assert BotConfig(nn_hidden=[32]).nn_hidden == [32]


def test_linear_model_behaviour_is_unchanged():
    """model_type: linear must still behave bit-for-bit like before the network existed (old golden: 61.55%)."""
    r = run_benchmark(n_bars=2000, seeds=[11], config_overrides={"model_type": "linear", "lock_trading_until_proven": False, "multi_timeframe": False,
                                                                 "learn_from_trades": False})
    assert r.seeds[0].directional_accuracy == pytest.approx(0.6155, abs=1e-4)
