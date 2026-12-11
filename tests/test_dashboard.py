"""Tests: local read-only web dashboard (frontend phase)."""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request

import pytest

from pcbp.config import BotConfig
from pcbp.dashboard import collect_state, render_page, serve
from pcbp.engine import TradingEngine
from pcbp.memory import Memory
from pcbp.paper import PaperBroker


@pytest.fixture()
def cfg(tmp_path):
    # trading mechanics under test, not the predictions-first lockout (tests/test_trade_learning.py)
    return BotConfig(data_dir=str(tmp_path / "data"), symbols=["BTC/USD"], lock_trading_until_proven=False)


def _run_bars(cfg, n=400):
    """Feed the engine real synthetic bars so persisted state exists."""
    from pcbp.synth import synthetic_bars

    broker = PaperBroker()
    engine = TradingEngine(cfg, broker)
    for bar in synthetic_bars(n=n, seed=7):
        broker.mark_price("BTC/USD", bar.close)
        engine.on_bar("BTC/USD", bar)
    return engine


def test_collect_state_empty_dir(tmp_path, cfg):
    """Cold start: no files at all — dashboard must still return sane state."""
    state = collect_state(cfg)
    assert state["symbols"]["BTC/USD"]["has_model"] is False
    assert state["symbols"]["BTC/USD"]["spark"] == []
    assert state["journal"] == []
    assert state["risk"]["kill_switch"] is False


def test_collect_state_reflects_persisted_memory(cfg):
    _run_bars(cfg, n=400)
    state = collect_state(cfg)
    s = state["symbols"]["BTC/USD"]
    assert s["has_model"] is True
    assert 0.0 <= s["accuracy"] <= 1.0
    assert s["n_updates"] > 0
    assert len(s["spark"]) > 0
    assert s["last_close"] is not None
    assert len(s["accuracy_history"]) > 0
    # journal has real events (trades and/or vetoes happened)
    assert state["journal"], "expected journal events after a run"
    types = {e.get("type") for e in state["journal"]}
    assert types & {"trade", "veto"}


def test_collect_state_survives_corrupted_files(tmp_path, cfg):
    """Corrupt window/journal must degrade to empty sections, not crash."""
    _run_bars(cfg, n=100)
    root = tmp_path / "data"
    (root / "window_BTC_USD.json").write_text("{ this is not json", encoding="utf-8")
    (root / "journal.jsonl").write_text(
        '{"type": "trade"\nnot json\n{"type": "veto", "symbol": "BTC/USD", "reason": "x"}\n',
        encoding="utf-8",
    )
    state = collect_state(cfg)
    assert state["symbols"]["BTC/USD"]["symbol"] == "BTC/USD"
    assert state["journal"]  # good lines survive, bad lines skipped


def test_render_page_valid_html(cfg):
    _run_bars(cfg, n=400)
    page = render_page(collect_state(cfg))
    assert page.startswith("<!doctype html>")
    for fragment in (
        "PCBP · crypto bot",
        "BTC/USD",
        "read-only",
        "coin flip",
        "95% target",
        "recent activity",
    ):
        assert fragment in page, f"missing {fragment!r}"
    # escaped output: a hostile symbol name must not inject markup
    cfg_bad = BotConfig(data_dir=cfg.data_dir, symbols=["<script>alert(1)</script>"])
    page_bad = render_page(collect_state(cfg_bad))
    assert "<script>alert" not in page_bad
    assert "&lt;script&gt;" in page_bad


def test_render_page_kill_switch_badge(cfg):
    _run_bars(cfg, n=50)
    mem = Memory(cfg.data_dir, "BTC/USD")
    mem.save_risk_state(
        {"peak_equity": 100000.0, "kill_switch": True, "kill_reason": "drawdown 20.0% >= 20.0%"}
    )
    page = render_page(collect_state(cfg))
    assert "KILL SWITCH ON" in page
    assert "drawdown 20.0%" in page


def test_dashboard_serves_http(cfg):
    """End-to-end: real stdlib server on an ephemeral loopback port."""
    _run_bars(cfg, n=300)
    port = 8901
    t = threading.Thread(target=lambda: serve(cfg, host="127.0.0.1", port=port, refresh_seconds=5), daemon=True)
    t.start()

    # wait for readiness without busy sleep abuse
    import time as _t

    deadline = _t.time() + 10
    last_err = None
    while _t.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
                body = r.read().decode("utf-8")
                assert r.status == 200
                assert "text/html" in r.headers["Content-Type"]
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            _t.sleep(0.1)
    else:
        pytest.fail(f"dashboard never came up: {last_err}")

    assert "PCBP · crypto bot" in body
    # unknown path → 404, only / is served
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/secret", timeout=2)
        raised = False
    except urllib.error.HTTPError as e:
        raised = e.code == 404
    assert raised

    # refresh header present when refresh_seconds > 0
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
        assert r.headers.get("Refresh") == "5"


def test_dashboard_serves_healthz(cfg):
    """/healthz is a liveness probe: 200 + JSON, independent of data_dir state."""
    _run_bars(cfg, n=50)
    port = 8903
    t = threading.Thread(
        target=lambda: serve(cfg, host="127.0.0.1", port=port, refresh_seconds=0), daemon=True
    )
    t.start()

    import time as _t

    deadline = _t.time() + 10
    last_err = None
    while _t.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as r:
                assert r.status == 200
                assert "application/json" in r.headers["Content-Type"]
                body = json.loads(r.read().decode("utf-8"))
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            _t.sleep(0.1)
    else:
        pytest.fail(f"/healthz never came up: {last_err}")

    assert body["ok"] is True
    assert body["service"] == "pcbp-dashboard"
    # probe must not be cached by intermediaries
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as r:
        assert r.headers.get("Cache-Control") == "no-store"


def test_dashboard_sigterm_exits_cleanly(cfg):
    """SIGTERM shuts the dashboard down via the clean path (docker stop parity).

    Runs serve() on the MAIN thread (signals are main-thread-only) in a child
    process, sends SIGTERM, and asserts exit code 0 with no traceback.
    """
    import subprocess
    import sys

    port = 8904
    code = (
        "import signal, sys\n"
        "from pcbp.config import BotConfig\n"
        "from pcbp.dashboard import serve\n"
        "cfg = BotConfig.load('config.yaml', overrides={'data_dir': %r})\n"
        # signal ourselves the moment the listener prints its banner
        "import threading, os\n"
        "def _stop():\n"
        "    import time\n"
        "    time.sleep(0.5)\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
        "threading.Thread(target=_stop, daemon=True).start()\n"
        "serve(cfg, host='127.0.0.1', port=%d, refresh_seconds=0)\n"
        "sys.exit(0)\n" % (str(cfg.data_dir), port)
    )
    p = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30, cwd=os.getcwd()
    )
    assert p.returncode == 0, f"stderr:\n{p.stderr}\nstdout:\n{p.stdout}"
    assert "dashboard stopped" in p.stdout
    assert "Traceback" not in p.stderr


def test_cli_dashboard_help(tmp_path, capsys, monkeypatch):
    """The CLI subcommand exists and parses."""
    from pcbp.cli import build_parser

    p = build_parser()
    args = p.parse_args(["dashboard", "--host", "127.0.0.1", "--port", "8123"])
    assert args.host == "127.0.0.1"
    assert args.port == 8123
    assert args.refresh == 10.0
    assert args.config == "config.yaml"


def test_cli_dashboard_warns_on_non_loopback(capsys):
    from pcbp.cli import main as cli_main

    class _Stop(Exception):
        pass

    import pcbp.dashboard as dash

    orig = dash.serve
    dash.serve = lambda *a, **k: (_ for _ in ()).throw(_Stop())
    try:
        with pytest.raises(_Stop):
            cli_main(["dashboard", "--host", "0.0.0.0"])
        out = capsys.readouterr().out
        assert "WARNING" in out
        assert "0.0.0.0" in out
    finally:
        dash.serve = orig
