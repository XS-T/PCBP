"""Tests: control API (pcbp/control.py) — auth, pause keeps learning, kill latch, close, overrides, validate."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest

from pcbp.config import BotConfig
from pcbp.control import BOUNDS, ControlState, Controller, start_api
from pcbp.engine import TradingEngine
from pcbp.paper import PaperBroker
from pcbp.synth import synthetic_bars

TOKEN = "t" * 32


def _cfg(tmp_path, **kw):
    cfg = BotConfig(symbols=["BTC/USD"], data_dir=str(tmp_path / "data"), **kw)
    cfg.fee_aware_gating = False  # trade on the static threshold so the tests can observe orders
    cfg.lock_trading_until_proven = False  # (the predictions-first lockout is tested in test_trade_learning.py)
    return cfg


def _engine(tmp_path, **kw):
    cfg = _cfg(tmp_path, **kw)
    broker = PaperBroker()
    return cfg, TradingEngine(cfg, broker), broker


def _feed(engine, broker, n=400, seed=3):
    for bar in synthetic_bars(n=n, seed=seed):
        broker.mark_price("BTC/USD", bar.close)
        engine.on_bar("BTC/USD", bar)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def api(tmp_path):
    cfg, engine, broker = _engine(tmp_path)
    ctl = Controller(cfg, engine, broker, offline=True)
    port = _free_port()
    srv = start_api(ctl, "127.0.0.1", port, TOKEN)
    base = f"http://127.0.0.1:{port}"

    def call(method, path, body=None, token=TOKEN):
        req = urllib.request.Request(base + path, method=method,
                                     data=json.dumps(body).encode() if body is not None else None)
        if token:
            req.add_header("X-Internal-Token", token)
        req.add_header("X-Acting-User", "alice")
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    yield ctl, engine, broker, call
    srv.shutdown()


def test_api_requires_token(api):
    _ctl, _e, _b, call = api
    assert call("GET", "/healthz", token=None)[0] == 200
    assert call("GET", "/api/status", token=None)[0] == 401
    assert call("GET", "/api/status", token="wrong-token-wrong-token")[0] == 401
    assert call("POST", "/api/control/pause", {"paused": True}, token=None)[0] == 401
    assert call("GET", "/api/status")[0] == 200


def test_api_not_started_without_strong_token(tmp_path, capsys):
    cfg, engine, broker = _engine(tmp_path)
    ctl = Controller(cfg, engine, broker, offline=True)
    assert start_api(ctl, "127.0.0.1", _free_port(), "") is None
    assert start_api(ctl, "127.0.0.1", _free_port(), "short") is None
    assert start_api(ctl, "127.0.0.1", 0, TOKEN) is None
    assert "NOT started" in capsys.readouterr().out


def test_pause_stops_orders_but_learning_continues(tmp_path):
    cfg, engine, broker = _engine(tmp_path, confidence_threshold=5e-4)
    ctl = Controller(cfg, engine, broker, offline=True)
    ctl.set_paused(True, "hub:alice")
    _feed(engine, broker, 400)
    assert engine.stats.trades == 0, "no orders while paused"
    assert broker.orders == []
    assert engine.stats.learning_updates > 100, "still learning from matured predictions"
    # persisted: a restart stays paused
    cfg2, engine2, broker2 = _engine(tmp_path)
    assert Controller(cfg2, engine2, broker2, offline=True).state.paused is True
    assert engine2.trading_paused is True
    # resumed: orders flow again
    ctl.set_paused(False, "hub:alice")
    _feed(engine, broker, 400, seed=5)
    assert engine.stats.trades > 0
    actions = [e["action"] for e in ctl.journal(100_000) if e.get("type") == "control"]
    assert actions[:2] == ["pause", "resume"]


def test_kill_switch_latches_and_resets(api, tmp_path):
    ctl, engine, broker, call = api
    code, body = call("POST", "/api/control/kill", {"on": True, "reason": "manual test"})
    assert code == 200 and body["on"] is True and "alice" in body["reason"]
    assert json.loads((tmp_path / "data" / "risk_state.json").read_text())["kill_switch"] is True
    _feed(engine, broker, 300)
    assert engine.stats.trades == 0, "kill switch vetoes every trade"
    code, body = call("POST", "/api/control/kill", {"on": False})
    assert code == 200 and body["on"] is False
    assert json.loads((tmp_path / "data" / "risk_state.json").read_text())["kill_switch"] is False


def test_overrides_are_clamped_applied_and_cleared(api):
    ctl, engine, _b, call = api
    base = engine.cfg.confidence_threshold
    code, body = call("POST", "/api/control/overrides", {"confidence_threshold": 5.0, "max_position_fraction": 0.0})
    assert code == 200
    assert engine.cfg.confidence_threshold == BOUNDS["confidence_threshold"][1]
    assert engine.cfg.max_position_fraction == BOUNDS["max_position_fraction"][0]
    assert call("POST", "/api/control/overrides", {"confidence_threshold": "nan"})[0] == 400
    call("POST", "/api/control/overrides", {"confidence_threshold": None, "max_position_fraction": None})
    assert engine.cfg.confidence_threshold == base


def test_close_positions_through_the_bots_broker(api):
    ctl, engine, broker, call = api
    broker.mark_price("BTC/USD", 100.0)
    broker.submit_order("BTC/USD", 2.0, "buy")
    assert broker.positions["BTC/USD"] > 0
    code, body = call("POST", "/api/control/close", {})
    assert code == 200 and body["results"]["BTC/USD"]["ok"]
    assert broker.positions.get("BTC/USD", 0.0) <= 1e-9
    code, body = call("POST", "/api/control/close", {"symbol": "DOGE/USD"})
    assert body["results"]["DOGE/USD"]["ok"] is False


def test_status_and_validate(api):
    ctl, engine, broker, call = api
    _feed(engine, broker, 400)
    ctl.health.last_iteration_at = time.time()
    code, s = call("GET", "/api/status")
    assert code == 200
    assert s["models"]["BTC/USD"]["n_updates"] > 0
    assert s["account"]["equity"] > 0 and s["offline"] is True
    assert len(s["prices"]["BTC/USD"]) == 120
    code, v = call("GET", "/api/validate")
    names = {c["name"]: c for c in v["checks"]}
    assert names["Learning from outcomes"]["ok"]
    assert names["Models loaded and finite"]["ok"]
    assert names["Real market data (not the offline simulator)"]["ok"] is False  # honest about the simulator
    assert call("GET", "/api/journal?limit=5")[0] == 200


def test_bad_requests(api):
    _c, _e, _b, call = api
    assert call("POST", "/api/control/nope", {})[0] == 404
    assert call("GET", "/api/nope")[0] == 404


def test_control_state_survives_corrupt_file(tmp_path):
    (tmp_path / "control.json").write_text("{not json")
    assert ControlState.load(tmp_path).paused is False


def test_loop_runs_api_and_honours_pause(tmp_path, monkeypatch):
    """End to end: `pcbp run --loop` with the API, paused from outside while it runs."""
    from pcbp.cli import main as cli_main

    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("symbols: ['BTC/USD']\ntrading_mode: paper\npoll_seconds: 1\n")
    monkeypatch.setenv("PCBP_API_TOKEN", TOKEN)
    port = _free_port()
    t = threading.Thread(target=cli_main, args=(["run", "--offline", "--loop", "--max-iterations", "6",
                                                 "--api-port", str(port)],), daemon=True)
    t.start()
    for _ in range(50):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1)
            break
        except OSError:
            time.sleep(0.1)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/control/pause", method="POST",
                                 data=b'{"paused": true}', headers={"X-Internal-Token": TOKEN})
    assert urllib.request.urlopen(req, timeout=5).status == 200
    t.join(timeout=30)
    assert json.loads((tmp_path / "data" / "control.json").read_text())["paused"] is True
