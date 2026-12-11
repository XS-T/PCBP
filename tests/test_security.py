"""Security & safety regression tests — one per NEX-69 audit finding.

Each test replays the exact repro from the QA Reviewer's audit report
(NEX-69) against the fixed code, so the vulnerability class can never
silently return.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from pcbp.alpaca import AlpacaClient, AlpacaError
from pcbp.config import BotConfig, TradingMode, TradingModeError
from pcbp.engine import TradingEngine
from pcbp.features import Bar
from pcbp.glm import GLMClient
from pcbp.memory import Memory
from pcbp.model import OnlineModel
from pcbp.paper import PaperBroker
from pcbp.risk import RiskGate


def _bar(i: float = 1.0, close: float = 100.0) -> Bar:
    return Bar(ts=i, open=close, high=close * 1.001, low=close * 0.999,
               close=close, volume=10.0)


# ---------------------------------------------------------------- F1 (HIGH)
def test_f1_partial_interlocks_resolved_mode_is_paper(tmp_path, monkeypatch):
    """1/4 interlocks (config only) must resolve to PAPER, never LIVE."""
    monkeypatch.delenv("PCBP_ALLOW_LIVE", raising=False)
    cfg = BotConfig(trading_mode=TradingMode.LIVE, data_dir=str(tmp_path))
    ok, missing = cfg.live_interlocks_satisfied()
    assert ok is False and len(missing) >= 2
    # the bug: (False, [...]) tuple was truthy -> resolved_mode == "live"
    assert cfg.resolved_mode == TradingMode.PAPER
    assert cfg.alpaca_base_url() == cfg.alpaca_paper_url


def test_f1_library_path_cannot_reach_live_client(tmp_path, monkeypatch):
    """AlpacaClient(cfg) with partial interlocks must refuse live, not
    construct a live-endpoint client."""
    monkeypatch.delenv("PCBP_ALLOW_LIVE", raising=False)
    monkeypatch.setenv("ALPACA_API_KEY_ID", "k")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "s")
    cfg = BotConfig(trading_mode=TradingMode.LIVE, data_dir=str(tmp_path))
    with pytest.raises(TradingModeError):
        AlpacaClient(cfg)  # type: ignore[call-arg]


def test_f1_explicit_live_mode_still_enforces_interlocks(tmp_path, monkeypatch):
    """Even an explicit mode='live' must pass config+env+ack-file checks."""
    monkeypatch.delenv("PCBP_ALLOW_LIVE", raising=False)
    monkeypatch.setenv("ALPACA_API_KEY_ID", "k")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "s")
    cfg = BotConfig(trading_mode=TradingMode.LIVE, data_dir=str(tmp_path))
    with pytest.raises(TradingModeError):
        AlpacaClient(cfg, mode=TradingMode.LIVE)
    # with the full chain satisfied the live client is reachable
    monkeypatch.setenv("PCBP_ALLOW_LIVE", "yes")
    (tmp_path / "LIVE_RISK_ACKNOWLEDGED").write_text("I ACCEPT LIVE TRADING RISK")
    client = AlpacaClient(cfg, mode=TradingMode.LIVE)
    assert client.mode == TradingMode.LIVE
    assert client.base.startswith("https://api.alpaca.markets")


# ---------------------------------------------------------------- F2 (MEDIUM)
def test_f2_nan_bar_rejected_at_parse():
    with pytest.raises(ValueError):
        Bar.from_dict({"t": 1.0, "o": 1.0, "h": 1.0, "l": 1.0,
                       "c": float("nan"), "v": 1.0})
    with pytest.raises(ValueError):
        Bar.from_dict({"t": float("inf"), "o": 1.0, "h": 1.0, "l": 1.0,
                       "c": 1.0, "v": 1.0})


def test_f2_nan_bar_rejected_at_engine(tmp_path):
    """A NaN bar constructed directly must not poison the engine."""
    cfg = BotConfig(symbols=["BTC/USD"], data_dir=str(tmp_path))
    eng = TradingEngine(cfg, PaperBroker())
    for i in range(40):
        eng.on_bar("BTC/USD", _bar(float(i), 100.0 + i * 0.1))
    before_w = eng.models["BTC/USD"].w.copy()
    bad = Bar(ts=100.0, open=math.nan, high=1.0, low=1.0,
              close=math.nan, volume=1.0)
    res = eng.on_bar("BTC/USD", bad)
    assert res["action"] == "rejected_nonfinite_bar"
    assert np.array_equal(eng.models["BTC/USD"].w, before_w)  # weights untouched
    # engine keeps learning on the next good bar
    good = eng.on_bar("BTC/USD", _bar(101.0, 110.0))
    assert good["action"] in ("hold", "buy", "sell", "warmup", "vetoed")


def test_f2_model_update_skips_non_finite():
    m = OnlineModel()
    m.update(np.zeros(12), 0.01)
    w_before = m.w.copy()
    assert m.update(np.full(12, np.nan), 0.01) is None
    assert m.update(np.zeros(12), float("nan")) is None
    assert m.update(np.zeros(11), 0.01) is None  # wrong-dim features
    assert np.array_equal(m.w, w_before)  # no update happened
    assert m.stats.n_updates == 1


def test_f2_nan_checkpoint_rejected_on_load():
    d = OnlineModel().to_dict()
    d["w"] = [float("nan")] * d["n_features"]
    with pytest.raises(ValueError):
        OnlineModel.from_dict(d)
    # Memory.load_model fails soft to a fresh model
    mem = Memory("/tmp/pcbp-f2-test", "BTC/USD")
    mem.save_model(OnlineModel())
    ckpt = json.loads(mem.checkpoint_path().read_text())
    ckpt["w"] = [float("nan")] * ckpt["n_features"]
    mem.checkpoint_path().write_text(json.dumps(ckpt))
    assert mem.load_model() is None


def test_f2_paper_broker_rejects_nan_marks_and_qty():
    b = PaperBroker()
    b.mark_price("X", float("nan"))
    b.mark_price("X", -1.0)
    b.mark_price("X", float("inf"))
    with pytest.raises(ValueError):
        b.submit_order("X", float("nan"), "buy")
    with pytest.raises(ValueError):
        b.submit_order("X", 1.0, "buy")  # no mark price accepted -> still raises


def test_f2_kill_switch_immune_to_nan_equity(tmp_path):
    cfg = BotConfig(data_dir=str(tmp_path))
    gate = RiskGate(cfg, data_dir=str(tmp_path))
    gate.observe_equity(1000.0)
    gate.observe_equity(float("nan"))  # must be ignored, not reset peak
    assert gate.state.peak_equity == 1000.0
    gate.observe_equity(400.0)  # 60% drawdown trips the switch
    assert gate.state.kill_switch is True


# ---------------------------------------------------------------- F3 (MEDIUM)
def test_f3_corrupted_window_entries_dropped_not_crash(tmp_path):
    mem = Memory(tmp_path, "BTC/USD")
    good = {"t": 1.0, "o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5, "v": 3.0}
    payload = {"symbol": "BTC/USD", "n": 3, "bars": [
        {"t": 1.0, "o": 1.0},          # truncated -> dropped
        "not-a-dict",                  # garbage -> dropped
        good,                          # valid -> kept
        {"t": 1.0, "o": 1.0, "h": 2.0, "l": 0.5, "c": float("nan"), "v": 1.0},  # NaN -> dropped
    ]}
    mem.window_path().write_text(json.dumps(payload))
    bars = mem.load_window()
    assert bars == [good]


def test_f3_corrupted_pending_entries_dropped(tmp_path):
    mem = Memory(tmp_path, "BTC/USD")
    ok = {
        "symbol": "BTC/USD", "ts": 1.0, "features": [0.1] * 12,
        "predicted_return": 0.001, "price_at_predict": 100.0,
        "matures_at": 400.0, "horizon_bars": 5,
    }
    bad_shape = dict(ok, features=[0.1, 0.2])          # wrong-dim -> dropped
    bad_nan = dict(ok, predicted_return=float("nan"))  # NaN -> dropped
    bad_extra = dict(ok, surprise=1)                   # unknown field -> dropped
    mem.pending_path().write_text(
        json.dumps({"pending": [ok, bad_shape, bad_nan, bad_extra]})
    )
    assert mem.load_pending() == [ok]


def test_f3_engine_starts_from_partially_corrupted_state(tmp_path):
    """The audit's crash-loop repro: engine construction must survive."""
    cfg = BotConfig(symbols=["BTC/USD"], data_dir=str(tmp_path))
    mem = Memory(tmp_path, "BTC/USD")
    mem.window_path().write_text(json.dumps({"bars": [{"t": 1.0, "o": 1.0}]}))
    mem.pending_path().write_text(json.dumps({"pending": [
        {"symbol": "BTC/USD", "ts": 1.0, "features": [0.1, 0.2],
         "predicted_return": 0.001, "price_at_predict": 100.0,
         "matures_at": 2.0, "horizon_bars": 5},
    ]}))
    eng = TradingEngine(cfg, PaperBroker())  # must not raise
    assert eng.pending == []
    res = eng.on_bar("BTC/USD", _bar(1.0))
    assert res["action"] != "rejected_nonfinite_bar"


# ---------------------------------------------------------------- F5 (MEDIUM)
def test_f5_kill_switch_survives_restart(tmp_path):
    cfg = BotConfig(symbols=["BTC/USD"], data_dir=str(tmp_path))
    eng1 = TradingEngine(cfg, PaperBroker())
    eng1.risk.observe_equity(1000.0)
    eng1.risk.observe_equity(500.0)  # 50% drawdown
    assert eng1.risk.state.kill_switch is True
    assert (tmp_path / "risk_state.json").exists()
    eng2 = TradingEngine(cfg, PaperBroker())  # restart
    assert eng2.risk.state.kill_switch is True  # latched
    assert eng2.risk.state.peak_equity == 1000.0


def test_f5_reset_kill_clears_persisted_latch(tmp_path):
    cfg = BotConfig(symbols=["BTC/USD"], data_dir=str(tmp_path))
    eng = TradingEngine(cfg, PaperBroker())
    eng.risk.observe_equity(1000.0)
    eng.risk.observe_equity(100.0)
    eng.risk.reset_kill_switch()
    saved = json.loads((tmp_path / "risk_state.json").read_text())
    assert saved["kill_switch"] is False
    eng2 = TradingEngine(cfg, PaperBroker())
    assert eng2.risk.state.kill_switch is False


# ---------------------------------------------------------------- F4 (MEDIUM)
def test_f4_broker_error_does_not_kill_loop(tmp_path, capsys, monkeypatch):
    """A raising broker must not abort the CLI loop; bars are skipped."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(
        "symbols: ['BTC/USD']\ntrading_mode: paper\npoll_seconds: 1\n"
        "confidence_threshold: 0.0001\nfee_aware_gating: false\nlock_trading_until_proven: false\n"
    )
    import pcbp.cli as cli
    from pcbp.cli import main as cli_main

    class ExplodingBroker(PaperBroker):
        def submit_order(self, *a, **kw):
            raise RuntimeError("HTTP 503")

    orig = cli.PaperBroker
    cli.PaperBroker = ExplodingBroker
    try:
        # speed the loop up: no real sleeping between iterations
        import time as _time_mod

        monkeypatch.setattr(_time_mod, "sleep", lambda s: None, raising=False)
        # iteration 1 feeds 10 bars, then 1/poll: ~54 bars > 30 warmup,
        # so a trade is genuinely attempted and submit_order raises
        rc = cli_main(["run", "--offline", "--loop", "--max-iterations", "45"])
    finally:
        cli.PaperBroker = orig
    out = capsys.readouterr().out
    assert rc == 0
    assert "bar skipped (broker/engine error)" in out


# ---------------------------------------------------------------- F6 (LOW)
def test_f6_hostile_config_numerics_clamped():
    cfg = BotConfig(max_position_fraction=10.0, max_drawdown_fraction=5.0,
                    min_equity=-1.0, horizon_bars=0, poll_seconds=0)
    assert cfg.max_position_fraction <= 1.0
    assert cfg.max_drawdown_fraction <= 1.0
    assert cfg.min_equity >= 0.0
    assert cfg.horizon_bars >= 1
    assert cfg.poll_seconds >= 1.0
    # NaN/negative fractions also clamp
    cfg2 = BotConfig(max_position_fraction=float("nan"))
    assert 0 < cfg2.max_position_fraction <= 1.0


# ---------------------------------------------------------------- F7 (LOW)
def test_f7_symbol_query_injection_neutralised(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY_ID", "k")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "s")
    c = AlpacaClient(BotConfig(), mode="paper")
    seen: list[str] = []
    monkeypatch.setattr(
        c, "_request",
        lambda method, path, **kw: seen.append(path) or {"bars": {}},
    )
    c.get_bars("BTC&symbols=ETHUSD")
    assert "&symbols=ETHUSD" not in seen[0]  # injected param neutralised
    assert "BTC%26symbols%3DETHUSD" in seen[0]


# ---------------------------------------------------------------- F8 (LOW)
def test_f8_non_https_endpoints_rejected():
    with pytest.raises(ValueError):
        GLMClient(api_key="k", base_url="http://evil.example")
    with pytest.raises(ValueError):
        AlpacaClient(BotConfig(alpaca_paper_url="http://paper.evil"), mode="paper")
    with pytest.raises(ValueError):
        AlpacaClient(BotConfig(alpaca_data_url="http://data.evil"), mode="paper")


# ---------------------------------------------------------------- F10 (LOW)
def test_f10_hostile_yaml_clean_error(tmp_path, capsys):
    (tmp_path / "config.yaml").write_text("a: [1, 2\nb: {")
    from pcbp.cli import main as cli_main

    rc = cli_main(["accuracy", "--config", str(tmp_path / "config.yaml")])
    assert rc == 2
    assert "invalid YAML" in capsys.readouterr().err


def test_f10_atomic_write_leaves_no_tmp_files_on_error(tmp_path):
    mem = Memory(tmp_path, "BTC/USD")

    class Unserialisable:
        pass

    with pytest.raises(TypeError):
        mem._atomic_write_json(tmp_path / "x.json", {"bad": Unserialisable()})
    leftovers = list(tmp_path.glob("*.tmp"))
    assert leftovers == []


# ---------------------------------------------------------------- INFO items
def test_info_nan_equity_cannot_disable_kill_switch_via_paper(tmp_path):
    """End-to-end F2: NaN marks can't poison equity or the drawdown gate."""
    cfg = BotConfig(symbols=["BTC/USD"], data_dir=str(tmp_path))
    broker = PaperBroker()
    eng = TradingEngine(cfg, broker)
    for i in range(35):
        broker.mark_price("BTC/USD", 100.0)
        eng.on_bar("BTC/USD", _bar(float(i), 100.0))
    broker.mark_price("BTC/USD", float("nan"))  # hostile mark ignored
    assert math.isfinite(broker.equity)
    eng.risk.observe_equity(broker.equity)
    assert math.isfinite(eng.risk.state.peak_equity)
