"""Tests: the dashboard views PCBP serves to the hub (trades, predictions, learning, settings, checks, equity)."""

from __future__ import annotations

import json

import pytest

from pcbp.control import SETTINGS, ControlState, Controller
from pcbp.views import JournalIndex, round_trips, veto_key

from tests.test_control import _engine, _feed, api  # noqa: F401  (fixture)


def test_round_trips_pair_old_and_new_style_events():
    ev = [  # old history: buy/sell only; newer: sell + lesson; hub close: lesson only
        {"ts": 1, "type": "trade", "symbol": "BTC/USD", "side": "buy", "qty": 1, "price": 100, "predicted_return": 0.01},
        {"ts": 2, "type": "trade", "symbol": "BTC/USD", "side": "sell", "qty": 1, "price": 110},
        {"ts": 3, "type": "trade", "symbol": "ETH/USD", "side": "buy", "qty": 2, "price": 10},
        {"ts": 4, "type": "trade", "symbol": "ETH/USD", "side": "sell", "qty": 2, "price": 9},
        {"ts": 4.5, "type": "trade_lesson", "symbol": "ETH/USD", "learned": True, "realized_return": -0.1},
        {"ts": 5, "type": "trade", "symbol": "BTC/USD", "side": "buy", "qty": 1, "price": 100},
        {"ts": 6, "type": "trade_lesson", "symbol": "BTC/USD", "reason": "closed by hub:alice", "exit_price": 105,
         "learned": True, "realized_return": 0.04},
        {"ts": 7, "type": "trade", "symbol": "BTC/USD", "side": "buy", "qty": 1, "price": 100},
    ]
    r = round_trips(ev, fee_bps=5.0)
    assert len(r["trips"]) == 3
    btc1, eth, btc2 = r["trips"]
    assert btc1["net_return"] == pytest.approx(0.10 - 0.001) and "learned" not in btc1
    assert eth["learned"] is True and eth["pnl"] < 0
    assert btc2["exit_reason"] == "closed by hub:alice" and btc2["exit_price"] == 105
    assert len(r["open"]) == 1 and r["summary"]["trips"] == 3 and r["summary"]["wins"] == 2


def test_journal_index_reads_incrementally(tmp_path):
    p = tmp_path / "journal.jsonl"
    p.write_text(json.dumps({"ts": 1, "type": "trade", "side": "buy"}) + "\n")
    idx = JournalIndex(p).refresh()
    assert len(idx.trades) == 1
    with open(p, "a") as fh:
        fh.write(json.dumps({"ts": 2, "type": "veto", "symbol": "BTC/USD", "reasons": ["equity 5.00 < min 100.00"]}) + "\n")
        fh.write('{"partial": ')  # a line still being written is left for next time
    idx.refresh()
    assert len(idx.trades) == 1 and len(idx.vetoes) == 1
    assert veto_key("equity 5.00 < min 100.00") == "equity # < min #"


def test_views_over_http(api):  # noqa: F811
    ctl, engine, broker, call = api
    with ctl.lock:
        _feed(engine, broker, n=300)
    for path in ("/api/trades", "/api/predictions", "/api/learning", "/api/settings", "/api/checks", "/api/equity",
                 "/api/journal?type=trade,veto&limit=50", "/api/journal?q=btc&limit=5"):
        code, body = call("GET", path)
        assert code == 200, (path, body)
    _, pr = call("GET", "/api/predictions")
    assert pr["rows"] and pr["summary"]["BTC/USD"]["n"] > 0, "graded predictions are logged"
    assert {"pred", "actual", "hit", "action"} <= set(pr["rows"][0])
    _, ln = call("GET", "/api/learning")
    m = ln["models"]["BTC/USD"]
    assert m["kind"] == "neural" and m["hidden"] == [16, 8] and "→" in m["architecture"]
    _, st = call("GET", "/api/status")
    assert "BTC/USD" in st["decisions"] and "BTC/USD" in st["gates"]
    _, eq = call("GET", "/api/equity")
    assert eq and eq[0]["equity"] > 0


def test_settings_change_live_persist_and_reject_bad_values(api, tmp_path):  # noqa: F811
    ctl, engine, broker, call = api
    code, body = call("POST", "/api/settings", {"max_open_positions": 5, "unlock_min_accuracy": 0.6,
                                                "learn_from_trades": False})
    assert code == 200
    assert ctl.cfg.max_open_positions == 5 and ctl.cfg.unlock_min_accuracy == 0.6 and ctl.cfg.learn_from_trades is False
    row = {r["key"]: r for r in body["settings"]}["max_open_positions"]
    assert row["override"] == 5 and row["config"] == 3
    # all-or-nothing: one bad value changes nothing
    code, err = call("POST", "/api/settings", {"max_open_positions": 2, "unlock_min_accuracy": 2})
    assert code == 400 and "between" in err["error"] and ctl.cfg.max_open_positions == 5
    code, err = call("POST", "/api/settings", {"symbols": ["DOGE/USD"]})
    assert code == 400 and "config.yaml" in err["error"]
    # kept across a restart, and null goes back to config.yaml
    st = ControlState.load(ctl.cfg.data_dir)
    assert st.settings["max_open_positions"] == 5
    call("POST", "/api/settings", {"max_open_positions": None})
    assert ctl.cfg.max_open_positions == 3
    j = ctl.journal_query(10, {"settings"}, None)
    assert j and j[-1]["by"] == "hub:alice"


def test_every_setting_is_a_real_config_field(tmp_path):
    cfg, engine, broker = _engine(tmp_path)
    for k in SETTINGS:
        assert hasattr(cfg, k), k
    Controller(cfg, engine, broker, offline=True)  # loads with defaults


def test_api_answers_strict_json_even_with_nan(api):  # noqa: F811
    ctl, engine, broker, call = api
    orig = ctl.status
    ctl.status = lambda: {**orig(), "x": float("nan"), "y": [float("inf")]}
    code, body = call("GET", "/api/status")
    assert code == 200 and body["x"] is None and body["y"] == [None]
