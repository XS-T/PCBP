"""Control API: lets a trusted controller (the Predictions Bot hub) see and steer a running bot loop.

Runs inside the `pcbp run --loop` process on its own thread, so it reads the live engine state and its changes
take effect on the next bar. It is OFF unless a port AND a token are configured:

    PCBP_API_PORT=8502  PCBP_API_TOKEN=<long random secret>  [PCBP_API_HOST=0.0.0.0]

Every request except GET /healthz must carry `X-Internal-Token: <token>` (constant-time compare). Bind it only
to a private network: it controls trading. What it can change is deliberately small and bounded:

  * pause / resume trading   — learning continues while paused (predictions are still made and graded)
  * kill switch on / reset   — the same latch the drawdown guard uses, persisted across restarts
  * close a position, or all — through the bot's own broker
  * two overrides            — confidence threshold and position size, clamped to safe ranges

Control state persists in <data_dir>/control.json, and every change is written to the journal with who asked.
"""

from __future__ import annotations

import hmac
import json
import math
import os
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import __version__

# overrides are clamped to these ranges (same spirit as the GLM-advice clamps)
BOUNDS = {
    "confidence_threshold": (5e-4, 1e-2),
    "max_position_fraction": (0.01, 0.25),
}
MAX_BODY = 16_384


@dataclass
class ControlState:
    paused: bool = False
    confidence_threshold: float | None = None
    max_position_fraction: float | None = None
    updated_by: str = ""
    updated_at: float = 0.0

    @classmethod
    def load(cls, data_dir: str | Path) -> "ControlState":
        p = Path(data_dir) / "control.json"
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        st = cls()
        st.paused = bool(d.get("paused", False))
        for k in BOUNDS:
            v = d.get(k)
            st.__dict__[k] = clamp(k, v) if v is not None else None
        st.updated_by = str(d.get("updated_by", ""))[:80]
        st.updated_at = float(d.get("updated_at", 0.0) or 0.0)
        return st

    def save(self, data_dir: str | Path) -> None:
        root = Path(data_dir)
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / "control.json.tmp"
        tmp.write_text(json.dumps(asdict(self)), encoding="utf-8")
        os.replace(tmp, root / "control.json")


def clamp(key: str, value: Any) -> float:
    lo, hi = BOUNDS[key]
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{key} must be a finite number")
    return float(min(max(v, lo), hi))


@dataclass
class LoopHealth:
    started_at: float = field(default_factory=time.time)
    last_iteration_at: float = 0.0
    iterations: int = 0
    last_bar_ts: dict[str, float] = field(default_factory=dict)
    errors: deque = field(default_factory=lambda: deque(maxlen=30))

    def error(self, msg: str) -> None:
        self.errors.append({"ts": time.time(), "message": str(msg)[:300]})


class Controller:
    """Shared by the loop and the API thread. `lock` serialises engine access."""

    def __init__(self, cfg, engine, broker, offline: bool) -> None:
        self.cfg, self.engine, self.broker, self.offline = cfg, engine, broker, offline
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.health = LoopHealth()
        self.base = {k: getattr(cfg, k) for k in BOUNDS}  # config values the overrides replace
        self.state = ControlState.load(cfg.data_dir)
        self.apply()

    # ---------------------------------------------------------------- state
    def apply(self) -> None:
        """Push the control state into the live engine/config."""
        self.engine.trading_paused = self.state.paused
        for k in BOUNDS:
            v = getattr(self.state, k)
            setattr(self.cfg, k, v if v is not None else self.base[k])

    def _journal(self, action: str, by: str, **extra) -> None:
        sym = self.cfg.symbols[0] if self.cfg.symbols else "PCBP"
        mem = self.engine.memories.get(sym)
        if mem is not None:
            mem.append_journal({"type": "control", "action": action, "by": by, **extra})

    def _changed(self, by: str) -> None:
        self.state.updated_by, self.state.updated_at = by[:80], time.time()
        self.state.save(self.cfg.data_dir)
        self.apply()

    def set_paused(self, paused: bool, by: str) -> dict:
        with self.lock:
            self.state.paused = bool(paused)
            self._changed(by)
            self._journal("pause" if paused else "resume", by)
        return self.control_view()

    def set_overrides(self, values: dict, by: str) -> dict:
        with self.lock:
            for k in BOUNDS:
                if k in values:
                    v = values[k]
                    setattr(self.state, k, None if v is None else clamp(k, v))
            self._changed(by)
            self._journal("overrides", by, **{k: getattr(self.state, k) for k in BOUNDS})
        return self.control_view()

    def set_kill(self, on: bool, by: str, reason: str = "") -> dict:
        with self.lock:
            risk = self.engine.risk
            if on:
                risk.state.kill_switch = True
                risk.state.kill_reason = (reason or "manual")[:120] + f" (by {by})"
                risk.persist()
            else:
                risk.reset_kill_switch()
            self._journal("kill_on" if on else "kill_reset", by, reason=reason[:120])
        return self.kill_view()

    def close(self, symbol: str | None, by: str) -> dict:
        """Close one position (or every bot position) through the bot's own broker."""
        with self.lock:
            acct = self.broker.get_account()
            targets = [symbol] if symbol else [s for s, q in acct.positions.items() if q > 1e-9]
            results = {}
            for s in targets:
                if s not in self.cfg.symbols:
                    results[s] = {"ok": False, "error": "not one of this bot's symbols"}
                    continue
                if acct.position(s) <= 1e-9:
                    results[s] = {"ok": True, "note": "no position"}
                    continue
                try:
                    self.broker.close_position(s)
                    results[s] = {"ok": True}
                    window = self.engine.windows.get(s) or []
                    if window:  # the close still teaches, at the last price the bot saw
                        self.engine.record_exit(s, float(window[-1].close), f"closed by {by}", ts=float(window[-1].ts))
                except Exception as e:  # noqa: BLE001 — report, never crash the API
                    results[s] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:200]}
            self._journal("close", by, results=results)
        return {"results": results}

    # ---------------------------------------------------------------- views
    def control_view(self) -> dict:
        return {**asdict(self.state), "effective": {k: getattr(self.cfg, k) for k in BOUNDS},
                "config": self.base, "bounds": BOUNDS}

    def kill_view(self) -> dict:
        st = self.engine.risk.state
        return {"on": bool(st.kill_switch), "reason": st.kill_reason, "peak_equity": st.peak_equity}

    def status(self) -> dict:
        eng, cfg = self.engine, self.cfg
        with self.lock:
            report = eng.accuracy_report()
            models = {}
            for sym, m in eng.models.items():
                s = m.stats
                models[sym] = {"n_updates": s.n_updates, "learning_rate": m.lr, "l2_reg": m.l2_reg,
                               "kind": getattr(m, "KIND", "linear"), "hidden": list(getattr(m, "hidden", ()) or []),
                               "network_share": round(m.network_share(), 4) if hasattr(m, "network_share") else None,
                               "migrated_from": getattr(m, "migrated_from", None),
                               "directional_accuracy": s.directional_accuracy, "rolling_accuracy": s.rolling_accuracy,
                               "trading_unlocked": self.engine.trading_unlocked(sym)[0],
                               "lock_reasons": self.engine.trading_unlocked(sym)[1],
                               "trade_lessons": s.trade_lessons, "trade_wins": s.trade_wins,
                               "outcomes": s.directional_hits + s.directional_misses,
                               "accuracy_history": list(s.accuracy_history)[-200:]}
            prices = {sym: [b.close for b in w[-120:]] for sym, w in eng.windows.items()}
            last_bar = {sym: (w[-1].ts if w else None) for sym, w in eng.windows.items()}
            pending = {sym: sum(1 for p in eng.pending if p.symbol == sym) for sym in cfg.symbols}
            stats = asdict(eng.stats)
        try:
            a = self.broker.get_account()
            account = {"equity": a.equity, "cash": a.cash, "buying_power": a.buying_power,
                       "positions": {k: v for k, v in a.positions.items() if abs(v) > 1e-12}, "mode": a.mode}
        except Exception as e:  # noqa: BLE001
            account = {"error": f"{type(e).__name__}: {e}"[:200]}
        h = self.health
        return {
            "bot": "pcbp", "version": __version__, "mode": str(cfg.trading_mode), "offline": self.offline,
            "symbols": list(cfg.symbols), "bar_interval": cfg.bar_interval, "horizon_bars": cfg.horizon_bars,
            "poll_seconds": cfg.poll_seconds, "accuracy_target": cfg.accuracy_target,
            "loop": {"started_at": h.started_at, "last_iteration_at": h.last_iteration_at, "iterations": h.iterations,
                     "last_bar_ts": last_bar, "errors": list(h.errors)},
            "control": self.control_view(), "kill_switch": self.kill_view(), "account": account,
            "accuracy": report, "models": models, "prices": prices, "pending": pending, "stats": stats,
        }

    def journal(self, limit: int) -> list[dict]:
        sym = self.cfg.symbols[0] if self.cfg.symbols else "PCBP"
        mem = self.engine.memories.get(sym)
        return mem.read_journal(limit=limit) if mem is not None else []

    def validate(self) -> dict:
        """Is the trading and learning system actually working? Each check: ok + plain-language detail."""
        s = self.status()
        now = time.time()
        checks = []

        def add(name, ok, detail, level=None):
            checks.append({"name": name, "ok": bool(ok), "detail": detail,
                           "level": level or ("ok" if ok else "fail")})

        it_age = now - s["loop"]["last_iteration_at"] if s["loop"]["last_iteration_at"] else None
        add("Bot loop running", it_age is not None and it_age < 3 * self.cfg.poll_seconds + 30,
            f"last loop {it_age:.0f}s ago" if it_age is not None else "no loop iteration yet")
        bar_ages = {k: (now - v) for k, v in s["loop"]["last_bar_ts"].items() if v}
        stale = [k for k, a in bar_ages.items() if a > 10 * max(60.0, self.cfg.poll_seconds)]
        add("Market data flowing", bar_ages and not stale,
            "fresh bars for every symbol" if bar_ages and not stale else
            (f"stale: {', '.join(stale)}" if stale else "no bars yet"))
        finite = all(math.isfinite(m["learning_rate"]) for m in s["models"].values())
        add("Models loaded and finite", s["models"] and finite, f"{len(s['models'])} model(s)")
        upd = sum(m["n_updates"] for m in s["models"].values())
        add("Learning from outcomes", upd > 0,
            f"{upd:,} learning updates; {sum(s['pending'].values())} predictions waiting to mature")
        ra = [m["rolling_accuracy"] for m in s["models"].values() if m["outcomes"] >= 50]
        add("Recent direction accuracy above a coin flip", bool(ra) and min(ra) > 0.5,
            ", ".join(f"{k} {m['rolling_accuracy']:.1%}" for k, m in s["models"].items()) or "not enough outcomes yet")
        if self.cfg.lock_trading_until_proven:
            unlocked = [k for k, m in s["models"].items() if m.get("trading_unlocked")]
            add("Predictions proven (trading unlocked)", bool(unlocked),
                (f"unlocked: {', '.join(unlocked)}; " if unlocked else "")
                + "; ".join(f"{k} waiting: {', '.join(m.get('lock_reasons') or [])}"
                            for k, m in s["models"].items() if not m.get("trading_unlocked")),
                level=None if unlocked else "warn")
        lessons = sum(m.get("trade_lessons", 0) for m in s["models"].values())
        add("Learning from its trades", True,
            f"{lessons} closed trades learned from" if self.cfg.learn_from_trades else "off (learn_from_trades: false)",
            level="ok")
        add("Broker reachable", "error" not in s["account"],
            s["account"].get("error") or f"{s['account'].get('mode')} account, equity {s['account'].get('equity', 0):,.2f}")
        add("Real market data (not the offline simulator)", not self.offline,
            "offline simulator: no Alpaca keys, it is learning simulated prices" if self.offline else "Alpaca feed")
        add("Kill switch clear", not s["kill_switch"]["on"], s["kill_switch"]["reason"] or "clear")
        add("Trading not paused", not s["control"]["paused"], "paused from the hub" if s["control"]["paused"] else "active")
        try:
            probe = Path(self.cfg.data_dir) / ".write-probe"
            probe.write_text("ok")
            probe.unlink()
            writable = True
        except OSError:
            writable = False
        add("Memory folder writable", writable, str(self.cfg.data_dir))
        return {"ok": all(c["level"] != "fail" for c in checks), "checks": checks, "at": now}


def make_handler(ctl: Controller, token: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "pcbp-control"
        sys_version = ""

        def log_message(self, *_a) -> None:  # never log tokens or bodies
            pass

        def _send(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _authed(self) -> bool:
            got = self.headers.get("X-Internal-Token", "")
            if not (token and got and hmac.compare_digest(got.encode(), token.encode())):
                self._send(401, {"error": "missing or wrong X-Internal-Token"})
                return False
            return True

        def _by(self) -> str:
            return ("hub:" + self.headers.get("X-Acting-User", "unknown"))[:80]

        def do_GET(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            if u.path == "/healthz":
                return self._send(200, {"ok": True, "service": "pcbp-control"})
            if not self._authed():
                return
            try:
                if u.path == "/api/status":
                    return self._send(200, ctl.status())
                if u.path == "/api/journal":
                    q = parse_qs(u.query)
                    limit = max(1, min(int((q.get("limit") or ["100"])[0]), 1000))
                    return self._send(200, ctl.journal(limit))
                if u.path == "/api/validate":
                    return self._send(200, ctl.validate())
            except Exception as e:  # noqa: BLE001
                return self._send(500, {"error": f"{type(e).__name__}: {e}"[:300]})
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._authed():
                return
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                return self._send(413, {"error": "body too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
            except (ValueError, json.JSONDecodeError) as e:
                return self._send(400, {"error": f"bad JSON: {e}"})
            path, by = urlparse(self.path).path, self._by()
            try:
                if path == "/api/control/pause":
                    return self._send(200, ctl.set_paused(bool(body.get("paused", True)), by))
                if path == "/api/control/kill":
                    return self._send(200, ctl.set_kill(bool(body.get("on", True)), by, str(body.get("reason", ""))))
                if path == "/api/control/close":
                    sym = body.get("symbol")
                    return self._send(200, ctl.close(str(sym) if sym else None, by))
                if path == "/api/control/overrides":
                    return self._send(200, ctl.set_overrides(body, by))
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001
                return self._send(500, {"error": f"{type(e).__name__}: {e}"[:300]})
            self._send(404, {"error": "not found"})

    return Handler


def start_api(ctl: Controller, host: str, port: int, token: str) -> ThreadingHTTPServer | None:
    """Start the control API on a daemon thread. Refuses to start without a token (fail closed)."""
    if not port:
        return None
    if not token or len(token) < 16:
        print("[pcbp] control API NOT started: set PCBP_API_TOKEN (16+ characters) to enable it")
        return None
    srv = ThreadingHTTPServer((host, port), make_handler(ctl, token))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, name="pcbp-control-api", daemon=True).start()
    print(f"[pcbp] control API on {host}:{port} (token required)")
    return srv
