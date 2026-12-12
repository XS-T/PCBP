"""Read-only views of PCBP for the hub's dashboard: trades, predictions, learning, checks, equity, journal.

Everything is built from what PCBP already keeps (the journal, model checkpoints, the per-coin predictions log,
equity samples), so a bot with months of history shows all of it. Big files are read incrementally (the journal)
or from the end (logs), never all at once per request.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter, deque
from pathlib import Path

from .memory import Memory

KEEP_TYPES = {"trade", "trade_lesson"}
RING_TYPES = {"trading_locked": 300, "trading_unlocked": 300, "control": 300, "bad_bar": 200, "model_migrated": 100,
              "settings": 300, "glm_advice": 100}


class JournalIndex:
    """Reads journal.jsonl incrementally: every trade event, the recent rest by type, and veto counts."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.ino = None
        self.trades: list[dict] = []
        self.rings: dict[str, deque] = {t: deque(maxlen=n) for t, n in RING_TYPES.items()}
        self.vetoes: deque = deque(maxlen=20_000)
        self.first_ts: float | None = None
        self.counts: Counter = Counter()

    def _reset(self) -> None:
        self.__init__(self.path)

    def refresh(self) -> "JournalIndex":
        try:
            st = self.path.stat()
        except OSError:
            return self
        if self.ino not in (None, st.st_ino) or st.st_size < self.offset:
            self._reset()  # rotated or truncated: start over
        self.ino = st.st_ino
        if st.st_size == self.offset:
            return self
        with open(self.path, "rb") as fh:
            fh.seek(self.offset)
            data = fh.read()
        end = data.rfind(b"\n")
        if end < 0:
            return self
        self.offset += end + 1
        for line in data[: end + 1].splitlines():
            try:
                e = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if not isinstance(e, dict):
                continue
            t = e.get("type", "")
            self.counts[t] += 1
            ts = e.get("ts")
            if isinstance(ts, (int, float)) and self.first_ts is None:
                self.first_ts = float(ts)
            if t in KEEP_TYPES:
                self.trades.append(e)
            elif t == "veto":
                self.vetoes.append((float(e.get("ts") or 0), e.get("symbol", ""), e.get("reasons") or []))
            elif t in self.rings:
                self.rings[t].append(e)
        return self


def _f(x, d=0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else d
    except (TypeError, ValueError):
        return d


def round_trips(events: list[dict], fee_bps: float) -> dict:
    """Pair buys and sells (and hub closes, recorded as trade lessons) into round trips, per coin."""
    fee_rt = 2.0 * fee_bps / 10_000.0
    trips, open_pos, last_trip = [], {}, {}
    for e in sorted(events, key=lambda x: _f(x.get("ts"))):
        sym, ts = e.get("symbol", ""), _f(e.get("ts"))
        if e.get("type") == "trade":
            qty, px = _f(e.get("qty")), _f(e.get("price"))
            if qty <= 0 or px <= 0:
                continue
            if e.get("side") == "buy":
                o = open_pos.get(sym)
                if o is None:
                    open_pos[sym] = {"symbol": sym, "entry_ts": ts, "qty": qty, "entry_price": px,
                                     "predicted_return": _f(e.get("predicted_return")), "mode": e.get("mode", "paper")}
                else:  # added to: average price
                    tot = o["qty"] + qty
                    o["entry_price"] = (o["entry_price"] * o["qty"] + px * qty) / tot
                    o["qty"] = tot
            elif e.get("side") == "sell":
                o = open_pos.get(sym)
                lt = last_trip.get(sym)
                if o is None and lt is not None and lt.get("_from_lesson") and abs(ts - lt["exit_ts"]) < 5:
                    # PCBP journals the lesson just before the sell: the trip exists; a partial sell keeps the rest open
                    if qty < lt["qty"] - 1e-12:
                        rest = dict(lt["_entry"], qty=lt["qty"] - qty)
                        open_pos[sym] = rest
                        lt.update(_trip(lt["_entry"], qty, lt["exit_price"], lt["exit_ts"], lt["exit_reason"], fee_rt),
                                  learned=lt.get("learned"), realized_return=lt.get("realized_return"))
                    lt["_from_lesson"] = False
                    continue
                if o is None:
                    continue
                q = min(qty, o["qty"])
                trips.append(_trip(o, q, px, ts, "sell signal", fee_rt))
                last_trip[sym] = trips[-1]
                o["qty"] -= q
                if o["qty"] <= 1e-12:
                    open_pos.pop(sym, None)
        elif e.get("type") == "trade_lesson":
            o = open_pos.pop(sym, None)
            exit_px = _f(e.get("exit_price"))
            if o is not None and exit_px > 0:
                reason = str(e.get("reason") or "closed")
                t = _trip(o, o["qty"], exit_px, ts, "sell signal" if reason == "signal" else reason, fee_rt)
                t.update(learned=bool(e.get("learned")), realized_return=_f(e.get("realized_return")),
                         _from_lesson=True, _entry=dict(o))
                trips.append(t)
                last_trip[sym] = t
                continue
            if o is not None:
                open_pos[sym] = o
            lt = last_trip.get(sym)  # an older layout: the lesson after the sell
            if lt is not None and abs(lt["exit_ts"] - ts) < 5 and "learned" not in lt:
                lt.update(learned=bool(e.get("learned")), realized_return=_f(e.get("realized_return")))
    for t in trips:
        t.pop("_from_lesson", None)
        t.pop("_entry", None)
    by = {}
    for t in trips:
        b = by.setdefault(t["symbol"], {"trips": 0, "wins": 0, "pnl": 0.0, "net_return_sum": 0.0})
        b["trips"] += 1
        b["wins"] += t["net_return"] > 0
        b["pnl"] += t["pnl"]
        b["net_return_sum"] += t["net_return"]
    n = len(trips)
    wins = sum(t["net_return"] > 0 for t in trips)
    summary = {"trips": n, "wins": wins, "win_rate": wins / n if n else None,
               "pnl": sum(t["pnl"] for t in trips), "avg_net_return": (sum(t["net_return"] for t in trips) / n) if n else None,
               "avg_hold_seconds": (sum(t["held_seconds"] for t in trips) / n) if n else None,
               "learned": sum(1 for t in trips if t.get("learned")), "by_symbol": by,
               "first_ts": trips[0]["entry_ts"] if trips else None}
    return {"trips": trips, "open": list(open_pos.values()), "summary": summary, "fee_bps": fee_bps}


def _trip(o: dict, qty: float, exit_px: float, ts: float, reason: str, fee_rt: float) -> dict:
    gross = exit_px / o["entry_price"] - 1.0
    net = gross - fee_rt
    return {"symbol": o["symbol"], "entry_ts": o["entry_ts"], "exit_ts": ts, "qty": qty,
            "entry_price": o["entry_price"], "exit_price": exit_px, "gross_return": gross, "net_return": net,
            "pnl": qty * o["entry_price"] * net, "held_seconds": max(0.0, ts - o["entry_ts"]),
            "predicted_return": o.get("predicted_return"), "exit_reason": reason, "mode": o.get("mode", "paper")}


def prediction_summary(rows: list[dict]) -> dict:
    """Hit rates overall, on trade signals, by size of the predicted move, and per hour (for the charts)."""
    n = len(rows)
    if not n:
        return {"n": 0}
    hits = sum(1 for r in rows if r.get("hit"))
    sig = [r for r in rows if r.get("thr") is not None and abs(_f(r.get("pred"))) >= _f(r.get("thr"))]
    mae = sum(abs(_f(r.get("pred")) - _f(r.get("actual"))) for r in rows) / n
    # does a bigger predicted move come true more often? (quintiles of |prediction|)
    srt = sorted(rows, key=lambda r: abs(_f(r.get("pred"))))
    buckets = []
    for i in range(5):
        part = srt[i * n // 5:(i + 1) * n // 5]
        if part:
            buckets.append({"max_abs_pred": abs(_f(part[-1].get("pred"))), "n": len(part),
                            "hit_rate": sum(1 for r in part if r.get("hit")) / len(part)})
    hourly: dict[int, list] = {}
    for r in rows:
        h = int(_f(r.get("at")) // 3600)
        hourly.setdefault(h, [0, 0])
        hourly[h][0] += 1
        hourly[h][1] += 1 if r.get("hit") else 0
    return {"n": n, "hit_rate": hits / n, "signals": len(sig),
            "signal_hit_rate": (sum(1 for r in sig if r.get("hit")) / len(sig)) if sig else None,
            "mae": mae, "by_size": buckets,
            "hourly": [{"ts": h * 3600, "n": v[0], "hit_rate": v[1] / v[0]} for h, v in sorted(hourly.items())]}


def veto_key(reason: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[-+]?\d[\d,.]*(e[-+]?\d+)?%?", "#", str(reason))).strip()


def model_detail(sym: str, m, engine, cfg, mem: Memory) -> dict:
    s = m.stats
    n = s.directional_hits + s.directional_misses
    thr, gate = engine.effective_threshold(sym)
    ok, why = engine.trading_unlocked(sym)
    ck = mem.checkpoint_path()
    try:
        cst = ck.stat()
        ck_info = {"file": ck.name, "bytes": cst.st_size, "saved_at": cst.st_mtime}
    except OSError:
        ck_info = {"file": ck.name, "bytes": None, "saved_at": None}
    hidden = list(getattr(m, "hidden", ()) or [])
    return {
        "symbol": sym, "kind": getattr(m, "KIND", "linear"), "hidden": hidden,
        "architecture": (f"{m.n_features} → " + " → ".join(str(h) for h in hidden) + " → 1 (tanh), plus a linear "
                         f"path on {getattr(m, 'n_linear', m.n_features)} inputs") if hidden else
                        f"linear on {m.n_features} inputs",
        "n_features": m.n_features, "n_linear": getattr(m, "n_linear", m.n_features),
        "network_share": round(m.network_share(), 4) if hasattr(m, "network_share") else None,
        "migrated_from": getattr(m, "migrated_from", None),
        "learning_rate": m.lr, "lr_decay": getattr(m, "lr_decay", None), "l2_reg": m.l2_reg,
        "nn_l2": getattr(m, "nn_l2", None), "y_scale": getattr(m, "y_scale", None),
        "n_updates": s.n_updates, "n_predictions": s.n_predictions, "outcomes": n,
        "directional_accuracy": s.directional_accuracy, "rolling_accuracy": s.rolling_accuracy,
        "rolling_window": s.rolling_window, "recent_total": s.recent_total, "mae": s.mae,
        "trade_lessons": s.trade_lessons, "trade_wins": s.trade_wins, "trade_net_sum": s.trade_net_sum,
        "accuracy_history": list(s.accuracy_history)[-1000:],
        "threshold": None if math.isinf(thr) else thr, "gate": gate,
        "trading_unlocked": ok, "lock_reasons": why,
        "unlock": {"outcomes": n, "needed": cfg.unlock_min_outcomes, "rolling_accuracy": s.rolling_accuracy,
                   "accuracy_needed": cfg.unlock_min_accuracy, "on": cfg.lock_trading_until_proven},
        "checkpoint": ck_info,
    }


def backups(mem: Memory) -> list[dict]:
    out = []
    try:
        for p in sorted(mem.backup_dir().glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True)[:100]:
            st = p.stat()
            out.append({"file": p.name, "bytes": st.st_size, "at": st.st_mtime})
    except OSError:
        pass
    return out


def checks_extra(idx: JournalIndex, now: float | None = None) -> dict:
    now = now or time.time()
    day = [v for v in idx.vetoes if v[0] >= now - 86400]
    reasons = Counter()
    for _ts, _sym, rs in day:
        for r in rs or ["(no reason)"]:
            reasons[veto_key(r)] += 1
    recent = [{"ts": ts, "symbol": sym, "reasons": rs} for ts, sym, rs in list(idx.vetoes)[-60:]][::-1]
    return {"vetoes_24h": len(day), "veto_reasons_24h": reasons.most_common(12), "recent_vetoes": recent,
            "bad_bars": list(idx.rings["bad_bar"])[-50:][::-1],
            "locks": (sorted(list(idx.rings["trading_locked"]) + list(idx.rings["trading_unlocked"]),
                             key=lambda e: _f(e.get("ts")))[-60:])[::-1],
            "controls": list(idx.rings["control"])[-60:][::-1],
            "settings_changes": list(idx.rings["settings"])[-60:][::-1],
            "event_counts": dict(idx.counts), "journal_since": idx.first_ts}


def read_equity(mem: Memory, limit: int = 4000) -> list[dict]:
    rows = Memory.tail_jsonl(mem.equity_path(), limit)
    return [{"ts": _f(r.get("ts")), "equity": _f(r.get("equity"))} for r in rows if _f(r.get("equity")) > 0]


def journal_filter(types: set[str] | None, q: str | None):
    ql = (q or "").lower().strip()

    def keep(row: dict) -> bool:
        if types and row.get("type") not in types:
            return False
        if ql and ql not in json.dumps(row, default=str).lower():
            return False
        return True
    return keep if (types or ql) else None


def file_size(path: Path) -> int | None:
    try:
        return os.path.getsize(path)
    except OSError:
        return None
