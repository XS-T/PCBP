"""Local web dashboard for PCBP — read-only window into the bot's brain.

Design constraints (matching the repo's security posture):

- **Zero new dependencies**: stdlib ``http.server`` + inline HTML/JS. The
  trading core must stay numpy-only, so the frontend ships inside
  the package with no node build step.
- **Read-only**: the dashboard never mutates bot state, never places
  orders, never writes files. It renders whatever the bot persisted.
- **Loopback-only by default**: binds 127.0.0.1 unless the operator
  explicitly passes ``--host``. It serves the bot's trading data; that
  stays on the machine it belongs to.
- **Live-pipe friendly**: the engine's journal is append-only, so the
  dashboard reads it fresh on every request — a running ``pcbp run
  --loop`` shows up here as it happens, with zero coupling between the
  two processes.

State it renders (all from ``data_dir``, never from the network):

- model checkpoints  → accuracy, learning rate, rolling window health
- window_<sym>.json  → price sparklines per symbol
- journal.jsonl      → recent trades/vetoes/GLM events + counters
- risk_state.json    → kill-switch latch + drawdown vs limit
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

from .config import BotConfig
from .features import Bar
from .memory import Memory

# journal event types the feed recognises (engine.py / tuner.py)
_EVENT_TYPES = ("trade", "veto", "glm_advice", "glm_advice_failed", "bad_bar")


def _fmt_pct(x: float | int | None) -> str:
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "—"
    return f"{v * 100:.2f}%"


def _fmt_num(x: float | int | None, nd: int = 2) -> str:
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    return f"{v:,.{nd}f}"


def _fmt_ts(ts: Any) -> str:
    try:
        import time as _t

        return _t.strftime("%H:%M:%S", _t.localtime(float(ts)))
    except (TypeError, ValueError, OverflowError, OSError):
        return "—"


def _finite(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def collect_state(config: BotConfig, journal_limit: int = 400) -> dict[str, Any]:
    """Read persisted state for every configured symbol. Never writes.

    Corrupted files degrade to empty sections — a broken window file must
    not take the dashboard (or a test) down with it.
    """
    state: dict[str, Any] = {
        "symbols": {},
        "risk": {},
        "journal": [],
        "counts": {"trade": 0, "veto": 0, "glm_advice": 0, "glm_advice_failed": 0, "bad_bar": 0},
        "generated_at": None,
    }

    # ---- risk latch (shared, single file) --------------------------------
    try:
        mem0 = Memory(config.data_dir, config.symbols[0] if config.symbols else "PCBP")
        saved = mem0.load_risk_state() or {}
        peak = _finite(saved.get("peak_equity"))
        state["risk"] = {
            "kill_switch": bool(saved.get("kill_switch", False)),
            "kill_reason": str(saved.get("kill_reason", "") or ""),
            "peak_equity": peak,
            "drawdown_limit_pct": config.max_drawdown_fraction * 100,
        }
    except Exception:  # noqa: BLE001 — dashboard must survive any bad state
        state["risk"] = {}

    # ---- per-symbol model + window --------------------------------------
    for sym in config.symbols:
        entry: dict[str, Any] = {"symbol": sym, "has_model": False}
        try:
            mem = Memory(config.data_dir, sym)
            model = mem.load_model()
            if model is not None:
                rep = model.accuracy_report(config.accuracy_target)
                entry.update(
                    {
                        "has_model": True,
                        "accuracy": rep["directional_accuracy"],
                        "rolling_accuracy": rep["rolling_accuracy"],
                        "n_outcomes": rep["n_outcomes"],
                        "n_updates": rep["n_updates"],
                        "learning_rate": rep["learning_rate"],
                        "mae": rep["mae"],
                        "rmse": rep["rmse"],
                        "meets_target": rep["meets_target"],
                        "target": rep["target"],
                        "accuracy_history": list(model.stats.accuracy_history),
                    }
                )
            bars = mem.load_window()
            closes: list[float] = []
            for b in bars:
                try:
                    closes.append(Bar.from_dict(b).close)
                except (KeyError, TypeError, ValueError):
                    continue  # already filtered by load_window; belt and braces
            entry["spark"] = closes[-120:]
            entry["last_close"] = closes[-1] if closes else None
            entry["window_len"] = len(closes)
        except Exception:  # noqa: BLE001
            pass
        state["symbols"][sym] = entry

    # ---- journal tail + counters ----------------------------------------
    try:
        first_mem = Memory(config.data_dir, config.symbols[0] if config.symbols else "PCBP")
        events = first_mem.read_journal(limit=journal_limit)
        state["journal"] = events
        for ev in events:
            t = ev.get("type")
            if t in state["counts"]:
                state["counts"][t] += 1
        if events:
            state["generated_at"] = events[-1].get("ts")
    except Exception:  # noqa: BLE001
        state["journal"] = []

    return state


# ----------------------------------------------------------------------
# HTML rendering — one self-contained page, no external assets.
# ----------------------------------------------------------------------
def render_page(state: dict[str, Any]) -> str:
    risk = state.get("risk", {})
    counts = state.get("counts", {})
    symbols = state.get("symbols", {})

    kill = bool(risk.get("kill_switch"))
    kill_badge = (
        f'<span class="badge bad">KILL SWITCH ON — {html.escape(str(risk.get("kill_reason", "")))}</span>'
        if kill
        else '<span class="badge ok">armed · monitoring drawdown</span>'
    )

    cards: list[str] = []
    for sym, s in symbols.items():
        target = s.get("target", 0.95)
        acc = s.get("accuracy")
        acc_html = _fmt_pct(acc) if acc is not None else "no data"
        meets = s.get("meets_target")
        target_cls = " ok" if meets else ""
        target_badge = (
            f'<span class="badge{" ok" if meets else ""}">target {_fmt_pct(target)}</span>'
            if acc is not None
            else ""
        )
        spark = s.get("spark") or []
        spark_html = _render_sparkline(spark)
        cards.append(
            f"""
      <section class="card">
        <h2>{html.escape(sym)} {target_badge}</h2>
        <div class="big{target_cls}">{acc_html}</div>
        <div class="sub">directional accuracy · {s.get('n_outcomes', 0):,} outcomes · {s.get('n_updates', 0):,} learning updates</div>
        <div class="spark">{spark_html}</div>
        <div class="kv">
          <div><span>rolling acc</span><b>{_fmt_pct(s.get('rolling_accuracy'))}</b></div>
          <div><span>last close</span><b>{_fmt_num(s.get('last_close'))}</b></div>
          <div><span>lr</span><b>{_fmt_num(s.get('learning_rate'), 6)}</b></div>
          <div><span>MAE</span><b>{_fmt_num(s.get('mae'), 6)}</b></div>
        </div>
      </section>"""
        )

    cards_html = "\n".join(cards) if cards else '<p class="empty">No symbols configured.</p>'

    # accuracy history chart across all symbols (inline SVG, no deps)
    chart_html = _render_accuracy_chart(symbols)

    # journal feed
    rows: list[str] = []
    for ev in state.get("journal", [])[-60:][::-1]:
        t = str(ev.get("type", "?"))
        sym = html.escape(str(ev.get("symbol", "")))
        detail = _event_detail(ev)
        rows.append(
            f'<tr><td class="mono">{_fmt_ts(ev.get("ts"))}</td>'
            f'<td><span class="tag {html.escape(t)}">{html.escape(t)}</span></td>'
            f'<td>{sym}</td><td>{detail}</td></tr>'
        )
    feed_html = (
        "\n".join(rows) if rows else '<tr><td colspan="4" class="empty">journal empty — run the bot</td></tr>'
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PCBP dashboard</title>
<style>
  :root {{
    --bg: #0d1117; --panel: #161b22; --border: #30363d;
    --text: #e6edf3; --dim: #8b949e; --ok: #3fb950; --bad: #f85149;
    --accent: #58a6ff; --gold: #d29922;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font: 14px/1.5 ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
    background: var(--bg); color: var(--text);
  }}
  header {{
    display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
    padding: 14px 20px; border-bottom: 1px solid var(--border);
    background: var(--panel);
  }}
  header h1 {{ font-size: 16px; margin: 0; letter-spacing: 1px; }}
  header .spacer {{ flex: 1; }}
  main {{ padding: 20px; max-width: 1200px; margin: 0 auto; }}
  .badge {{
    display: inline-block; padding: 2px 10px; border-radius: 10px;
    font-size: 12px; border: 1px solid var(--border); color: var(--dim);
  }}
  .badge.ok {{ color: var(--ok); border-color: var(--ok); }}
  .badge.bad {{ color: var(--bad); border-color: var(--bad); }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 8px; padding: 16px;
  }}
  .card h2 {{ font-size: 14px; margin: 0 0 8px; color: var(--accent); }}
  .big {{ font-size: 30px; font-weight: 700; }}
  .big.ok {{ color: var(--ok); }}
  .sub {{ color: var(--dim); font-size: 12px; margin: 4px 0 10px; }}
  .spark {{ height: 46px; margin: 6px 0; }}
  .kv {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 8px; }}
  .kv div {{ display: flex; justify-content: space-between; font-size: 12px; }}
  .kv span {{ color: var(--dim); }}
  .chart-card {{ margin-top: 16px; }}
  .chart-card svg {{ width: 100%; height: 180px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--dim); font-weight: 400; text-transform: uppercase; font-size: 11px; }}
  .mono {{ color: var(--dim); }}
  .tag {{
    display: inline-block; padding: 1px 8px; border-radius: 9px; font-size: 11px;
    border: 1px solid var(--ref-border, var(--border)); color: var(--ref-color, var(--dim));
  }}
  .tag.trade {{ --ref-color: var(--accent); --ref-border: var(--accent); }}
  .tag.veto {{ --ref-color: var(--gold); --ref-border: var(--gold); }}
  .tag.bad_bar, .tag.glm_advice_failed {{ --ref-color: var(--bad); --ref-border: var(--bad); }}
  .tag.glm_advice {{ --ref-color: var(--ok); --ref-border: var(--ok); }}
  .empty {{ color: var(--dim); text-align: center; padding: 18px; }}
  footer {{
    padding: 12px 20px; color: var(--dim); font-size: 11px;
    border-top: 1px solid var(--border); margin-top: 24px;
  }}
</style>
</head>
<body>
<header>
  <h1>PCBP · crypto bot</h1>
  <span class="badge">read-only</span>
  {kill_badge}
  <span class="spacer"></span>
  <span class="badge">trades {counts.get('trade', 0):,}</span>
  <span class="badge">vetoes {counts.get('veto', 0):,}</span>
  <span class="badge">glm {counts.get('glm_advice', 0):,}</span>
  <span class="badge">dd limit {_fmt_num(risk.get('drawdown_limit_pct'), 1)}%</span>
</header>
<main>
  <div class="grid">
{cards_html}
  </div>
  <section class="card chart-card">
    <h2>rolling directional accuracy — learning curve</h2>
    {chart_html}
    <div class="sub">per-symbol accuracy history from model checkpoints; 50% = coin flip, dashed line = target 95%</div>
  </section>
  <section class="card chart-card">
    <h2>recent activity — journal tail</h2>
    <table>
      <thead><tr><th>time</th><th>type</th><th>symbol</th><th>detail</th></tr></thead>
      <tbody>
      {feed_html}
      </tbody>
    </table>
  </section>
</main>
<footer>PCBP local dashboard · binds loopback by default · renders persisted memory only · never trades</footer>
</body>
</html>"""


def _event_detail(ev: dict[str, Any]) -> str:
    t = ev.get("type")
    if t == "trade":
        return (
            f"{html.escape(str(ev.get('side', '?')))} {_fmt_num(ev.get('qty'), 6)} "
            f"@ {_fmt_num(ev.get('price'))} · pred {_fmt_num(ev.get('predicted_return'), 5)}"
        )
    if t == "veto":
        return html.escape(f"{ev.get('reason', '?')} · |pred| {_fmt_num(ev.get('predicted_return'), 5)}")
    if t == "glm_advice":
        return html.escape(str(ev.get("applied", "")) or "applied")
    if t == "glm_advice_failed":
        return html.escape(str(ev.get("reason", "")) or "failed")
    if t == "bad_bar":
        return html.escape(f"rejected close={ev.get('close', '?')}")
    return "—"


def _render_sparkline(values: list[float]) -> str:
    if not values:
        return '<div class="empty">no bars yet</div>'
    if len(values) == 1:
        values = values * 2
    w, h = 300, 46
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    pts = [
        (i * w / (len(values) - 1), h - 2 - (v - lo) / span * (h - 4))
        for i, v in enumerate(values)
    ]
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return (
        f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" role="img" aria-label="price sparkline">'
        f'<polyline fill="none" stroke="#58a6ff" stroke-width="1.5" points="{path}"/></svg>'
    )


def _render_accuracy_chart(symbols: dict[str, Any]) -> str:
    """Inline-SVG multi-series chart of accuracy history per symbol."""
    w, h = 1000, 180
    pad_l, pad_r, pad_t, pad_b = 40, 10, 10, 22
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    palette = ["#58a6ff", "#3fb950", "#d29922", "#f85149", "#bc8cff", "#39c5cf"]
    # y axis 40%..100% so the coin-flip line and the target are both visible
    y_min, y_max = 0.40, 1.00

    def y_of(v: float) -> float:
        return pad_t + (y_max - v) / (y_max - y_min) * plot_h

    parts: list[str] = []
    # gridlines: 50% coin flip + 95% target
    for v, label, color in ((0.50, "50% coin flip", "#8b949e"), (0.95, "95% target", "#3fb950")):
        yy = y_of(v)
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" '
            f'stroke="{color}" stroke-dasharray="4 4" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="2" y="{yy + 4:.1f}" fill="{color}" font-size="10">{label}</text>'
        )
    series_index = 0
    for sym, s in symbols.items():
        hist = s.get("accuracy_history") or []
        if len(hist) < 2:
            continue
        color = palette[series_index % len(palette)]
        series_index += 1
        n = len(hist)
        pts = [
            (pad_l + i * plot_w / (n - 1), y_of(min(max(float(v), y_min), y_max)))
            for i, v in enumerate(hist)
        ]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.5" points="{path}"/>'
        )
        lx, ly = pts[-1]
        parts.append(
            f'<text x="{lx - 8:.1f}" y="{ly - 6:.1f}" fill="{color}" font-size="10" text-anchor="end">{html.escape(sym)}</text>'
        )
    if not parts:
        return '<div class="empty">no accuracy history yet — the model needs a few hundred bars first</div>'
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="accuracy history chart">'
        + "".join(parts)
        + "</svg>"
    )


# ----------------------------------------------------------------------
# stdlib HTTP server
# ----------------------------------------------------------------------
def serve(
    config: BotConfig,
    host: str = "127.0.0.1",
    port: int = 8501,
    refresh_seconds: float = 10.0,
    open_browser: bool = False,
) -> None:  # pragma: no cover — interactive server, exercised via unit path
    """Serve the dashboard until interrupted. Read-only, loopback default."""
    import webbrowser
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 — stdlib naming
            if self.path == "/healthz":
                # Liveness probe for Docker HEALTHCHECK / Traefik / orchestrators.
                # Liveness only by design: it never touches data_dir, so a broken
                # or unreadable data directory still answers 200 (the dashboard is
                # a viewer; readiness of the *view* is the "/" route's problem).
                body = b'{"ok": true, "service": "pcbp-dashboard"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path not in ("/", "/index.html", "/?refresh"):
                self.send_error(404)
                return
            try:
                body = render_page(collect_state(config)).encode("utf-8")
            except Exception as e:  # noqa: BLE001 — always answer the browser
                body = (
                    "<html><body><h1>PCBP dashboard error</h1><pre>"
                    + html.escape(repr(e))
                    + "</pre></body></html>"
                ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if refresh_seconds > 0:
                self.send_header("Refresh", f"{int(refresh_seconds)}")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # keep stdout quiet
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"[pcbp] dashboard: http://{host}:{port}/ (Ctrl-C to stop)")
    if open_browser:
        webbrowser.open(f"http://{host}:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[pcbp] dashboard stopped")
    finally:
        server.server_close()

    # Containers send SIGTERM (STOPSIGNAL, docker stop, orchestrators). Serve
    # in bounded slices instead of serve_forever() so the signal handler can
    # run on the main thread and shut the listener down cleanly — same exit
    # path as Ctrl-C, no traceback.
    import signal

    stop = {"flag": False}

    def _on_term(signum, frame):  # noqa: ANN001, ARG001 — signal API shape
        stop["flag"] = True

    restore: dict[int, object] = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                restore[sig] = signal.signal(sig, _on_term)
            except ValueError:
                pass  # not the main thread (tests run serve() in a thread) — Ctrl-C path only
        # bounded wait: without a timeout, PEP 475 would retry the blocking
        # select() after the handler runs and the loop would never observe the flag
        server.timeout = 1.0
        while not stop["flag"]:
            server.handle_request()
    except KeyboardInterrupt:
        pass
    finally:
        for sig, prev in restore.items():
            signal.signal(sig, prev)  # type: ignore[arg-type]
        server.server_close()
        print("\n[pcbp] dashboard stopped")
