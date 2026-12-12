"""Trading engine: the loop that syncs data, predicts, grades its old predictions, trades and learns."""
import random
import threading
import time
import traceback
from datetime import datetime, timedelta, timezone

import numpy as np
from sqlalchemy import select

from . import coinpicker, config, reality
from .brokers import get_broker
from .db import (BuyLog, EquitySnapshot, Position, Prediction, Trade, get_setting, get_settings, log, now, session,
                 set_setting)
from .features import EXIT_REASONS, FEATURES, build_features, round_trip_cost, simulate_trades
from . import minutes, mtf
from .learner import brain
from .market_data import BENCH, HOUR, get_prices, load_candles, measured_half_spread, sync_candles, tf_seconds

TICK_SECONDS = 30
PENDING_EXIT = 1e18  # stop-price sentinel: position must be sold ASAP


class Engine:
    def __init__(self):
        self.lock = threading.RLock()
        self.thread = None
        self.stop_event = threading.Event()
        self.synced_hour = 0
        self.last_bar_close = 0
        self.last_model_version = None
        self.status = {"running": False, "last_tick": None, "last_error": None, "phase": "idle",
                       "next_bar_close": None, "latest": {}}
        self._brokers = {}
        self._acct = {}
        self.last_fee_sync = 0
        self.symbols_checked = False
        self.data_ready = False

    # ---------- lifecycle ----------
    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def _run(self):
        self.status["running"] = True
        log("Engine started")
        while not self.stop_event.is_set():
            try:
                self.tick()
                self.status["last_error"] = None
            except Exception as e:
                self.status["last_error"] = f"{e!r}"
                log(f"Engine error: {e!r}\n{traceback.format_exc()[-1500:]}", "error")
            self.status["last_tick"] = now()
            self.stop_event.wait(TICK_SECONDS)
        self.status["running"] = False
        log("Engine stopped")

    def broker(self, mode):
        if mode not in self._brokers:
            self._brokers[mode] = get_broker(mode)
        return self._brokers[mode]

    def reset_brokers(self):
        self._brokers = {}
        self._acct = {}
        self.symbols_checked = False

    # ---------- main tick ----------
    def tick(self):
        st = get_settings()
        symbols = list(dict.fromkeys([BENCH] + st["symbols"]))
        tfs = tf_seconds(st["timeframe"])

        # 1) pull fresh candles shortly after each hour closes
        hour = (now() // HOUR) * HOUR
        if self.synced_hour == 0 or (self.synced_hour < hour and now() - hour > 20):
            self.status["phase"] = "syncing data"
            ok = 0
            for i, sym in enumerate(symbols):
                self.status["backfill"] = {"done": i, "total": len(symbols), "symbol": sym}
                try:
                    sync_candles(sym, st["history_days"])
                    ok += 1
                except Exception as e:
                    log(f"Data sync failed for {sym}: {e!r}", "warn")
            self.status["backfill"] = {"done": len(symbols), "total": len(symbols), "symbol": None, "failed": len(symbols) - ok}
            self.synced_hour = hour
            self.data_ready = self.check_data_ready(st, symbols)

        # 1c) 1-minute candles for the multi-timeframe view: in the background, never blocking this tick (the first
        #     run downloads all of Alpaca's history, resuming where it left off after a restart)
        minutes.sync_in_background(symbols, st)
        self.status["minutes"] = {s: {k: c.get(k) for k in ("pct", "done", "ok", "error")}
                                  for s, c in minutes.status["coins"].items()}
        if minutes.status["done"] and not get_setting("mtf_history_trained") and brain.model is not None \
                and not brain.training:
            set_setting("mtf_history_trained", True)
            brain.last_train_ts = 0  # all minute history is in: retrain once so the model sees every candle size
        # 2) first model / periodic retrain — only once the history is actually there
        if self.data_ready and not brain.training and (
                brain.model is None or now() - brain.last_train_ts > st["retrain_hours"] * 3600):
            threading.Thread(target=brain.train, kwargs={"reason": "initial" if brain.model is None else "scheduled"},
                             daemon=True).start()

        # 2b) optional: re-pick the coin list from the data once a week
        if (st.get("auto_pick_coins") and self.data_ready and brain.model is not None and not brain.training
                and not coinpicker.state["running"] and now() - (get_setting("last_coin_scan") or 0) > 7 * 86400):
            coinpicker.start_scan(brain, self.broker(st["mode"]), then_apply=int(st["auto_pick_count"]))

        # 3) everything about money comes from Alpaca: account, fee tier, positions, fees charged
        self.status["phase"] = "syncing with Alpaca"
        self.sync_with_alpaca(st)
        st = get_settings()

        # 4) intrabar risk management (stops / targets) on every tick
        self.status["phase"] = "managing positions"
        self.manage_stops(st)

        # 5) new bar closed -> grade, learn, predict, trade
        btc = load_candles(BENCH, st["timeframe"], limit=3)
        if len(btc):
            bar_close = int(btc["ts"].iloc[-1]) + tfs
            self.status["next_bar_close"] = bar_close + tfs
            # also re-run right after a new model is promoted so it acts without waiting for the next bar
            if bar_close > self.last_bar_close or brain.version != self.last_model_version:
                self.status["phase"] = "new bar"
                self.on_new_bar(st, bar_close)
                self.last_bar_close = bar_close
                self.last_model_version = brain.version

        self.snapshot_equity(st)
        self.check_daily_loss(st)
        self.status["phase"] = "waiting"

    def check_data_ready(self, st, symbols):
        short = [s for s in symbols if len(load_candles(s, st["timeframe"], limit=300)) < 300]
        if short:
            self.status["data_note"] = f"Not enough history yet for: {', '.join(short)}"
            log(self.status["data_note"], "warn")
        else:
            self.status["data_note"] = None
        return len(short) < len(symbols) and BENCH not in short  # BTC context + at least one coin

    # ---------- bar processing ----------
    def on_new_bar(self, st, bar_close):
        reality.exclude_predictions_in_ranges()
        n = self.resolve_predictions(st)
        if n:
            brain.refit_calibrator()
            brain.tune_threshold()
            st = get_settings()
        self.status["reality"] = reality.monitor(brain, st)  # self-correction when confidence doesn't match reality
        st = get_settings()
        if brain.model is None:
            return
        preds = self.predict_all(st)
        trusted = {k: v for k, v in preds.items() if not v["abstain"]}
        self.signal_exits(st, trusted)
        if st["trading_enabled"] and not st["kill_switch"]:
            if st["mode"] == "live" and get_setting("guard_pause", False):
                if any(d["prob"] >= st["entry_threshold"] for d in trusted.values()):
                    log("Live entries paused by the reality check (recent results fell short of stated confidence) "
                        "— waiting for a retrained model to pass the edge check")
            elif brain.edge_ok or st["mode"] == "paper":  # paper keeps trading so it can learn
                self.entries(st, trusted)
            elif any(d["prob"] >= st["entry_threshold"] for d in trusted.values()):
                log("Signal skipped: current model hasn't shown an after-fee edge on unseen data yet")

    def predict_all(self, st):
        """Predict every coin — but only TRUST a prediction that passes every reality check. Failed checks are
        recorded as abstentions with the reason; they're still graded later (so you can see whether abstaining was
        right) but never traded on and never used to calibrate confidence."""
        tf, tfs, h = st["timeframe"], tf_seconds(st["timeframe"]), st["horizon_bars"]
        btc = load_candles(BENCH, tf, limit=400)
        try:
            live = get_prices(st["symbols"])
        except Exception:
            live = {}
        out, checks = {}, {}
        for sym in st["symbols"]:
            df = load_candles(sym, tf, limit=400)
            if len(df) < 250:
                continue
            f = build_features(df, None if sym == BENCH else btc)
            f = mtf.attach(f.iloc[-60:], sym, tfs)  # multi-timeframe view at this candle
            row = f.iloc[[-1]]
            det = brain.predict_detail(row)
            if det is None:
                continue
            bar_close = int(row["ts"].iloc[0]) + tfs
            feats = {k: (None if np.isnan(v) else float(v)) for k, v in row[FEATURES + ["atr"]].iloc[0].items()}
            # ---- reality checks ----
            problems = reality.check_data(sym, load_candles(sym, "1h", limit=300), st, live.get(sym))
            ood, ood_feats = reality.check_ood(feats, brain.feature_ranges, st["ood_max_features"])
            problems += ood
            problems += reality.check_disagreement(det["components"], st["max_model_disagreement"])
            if sym in (st.get("paused_symbols") or []):
                problems.append("paused by you")
            if reality.in_bad_range(reality.bad_ranges(sym), bar_close - 48 * 3600, bar_close):
                problems.append("recent candles are inside a range you marked as bad data")
            reason = "; ".join(problems) or None
            for pr in problems:
                if pr != "paused by you":
                    reality.event(pr.split(":")[0].replace(" ", "_"), pr, sym)
            checks[sym] = {"ok": not problems, "problems": problems, "ood_features": ood_feats,
                           "components": det["components"]}
            with session() as s:
                exists = s.scalar(select(Prediction.id).where(Prediction.symbol == sym, Prediction.ts == bar_close,
                                                              Prediction.timeframe == tf))
                if exists:
                    pid = exists
                    if reason:  # a check that fails on a re-run still gets recorded on the prediction
                        s.get(Prediction, pid).abstain_reason = reason
                else:
                    p = Prediction(symbol=sym, timeframe=tf, ts=bar_close, price=float(row["close"].iloc[0]),
                                   prob_raw=det["raw"], prob=det["prob"], model_version=brain.version,
                                   horizon=h, resolve_ts=bar_close + h * tfs, features=feats, abstain_reason=reason)
                    s.add(p)
                    s.flush()
                    pid = p.id
            out[sym] = {"prob": det["prob"], "raw": det["raw"], "price": float(row["close"].iloc[0]),
                        "features": feats, "prediction_id": pid, "abstain": reason}
        self.status["latest"] = {k: {"prob": v["prob"], "price": v["price"], "abstain": v["abstain"]}
                                 for k, v in out.items()}
        self.status["checks"] = checks
        return out

    def resolve_predictions(self, st):
        """Grade predictions whose horizon has passed — the bot's report card. Each one is graded as the trade the
        bot would really have taken: enter at the next hour's open + spread, Alpaca fee in coin, stop / target /
        trailing stop checked hour by hour, sell at the bid, fee again. Win = it made money after all that.
        Predictions graded by an older, simpler rule are re-graded once the same way."""
        graded = 0
        with session() as s:
            due = s.scalars(select(Prediction).where(
                ((Prediction.resolved.is_(False)) & (Prediction.resolve_ts <= now()))
                | ((Prediction.resolved.is_(True)) & (Prediction.net_return.is_(None))
                   & (Prediction.fwd_return.is_not(None))))).all()
            by_sym = {}
            for p in due:
                by_sym.setdefault(p.symbol, []).append(p)
            for sym, preds in by_sym.items():
                hourly = load_candles(sym, "1h")
                if hourly.empty:
                    continue
                last_open = int(hourly["ts"].iloc[-1])
                closes = dict(zip(hourly["ts"].astype(int), hourly["close"]))
                for p in preds:
                    if last_open < p.resolve_ts - HOUR:  # path not complete yet
                        if not p.resolved and now() - p.resolve_ts > 3 * 86400:
                            p.resolved = True  # data gap — give up on this one
                        continue
                    hours = max(1, (p.resolve_ts - p.ts) // HOUR)
                    atr = (p.features or {}).get("atr") or p.price * 0.02
                    sim_st = {**st, "horizon_hours": hours}
                    net, reason, ok = simulate_trades([p.ts], [atr], hourly, hours, sim_st)
                    if not ok[0]:
                        if not p.resolved and now() - p.resolve_ts > 3 * 86400:
                            p.resolved = True
                        continue
                    end_close = closes.get(p.resolve_ts - HOUR)
                    if end_close:
                        p.fwd_return = end_close / p.price - 1
                    p.net_return = float(net[0])
                    p.exit_reason = EXIT_REASONS[int(reason[0])]
                    p.outcome = int(p.net_return > 0)
                    p.resolved = True
                    graded += 1
        if graded:
            log(f"Graded {graded} predictions as realistic trades (fees, spread, stop/target)")
        return graded

    # ---------- trading ----------
    def open_positions(self, mode=None):
        with session() as s:
            q = select(Position)
            if mode:
                q = q.where(Position.mode == mode)
            return s.scalars(q).all()

    def account(self, mode, max_age=20):
        """Alpaca account snapshot (cached briefly). Capital, cash, equity all come from here."""
        hit = self._acct.get(mode)
        if hit and time.time() - hit[1] < max_age:
            return hit[0]
        a = self.broker(mode).account()
        self._acct[mode] = (a, time.time())
        return a

    def equity(self, mode):
        a = self.account(mode)
        return a["equity"], a["buying_power"]

    # ---------- spending limits ----------
    def spending(self, mode, st=None) -> dict:
        """Where the bot stands against your spending limits (0 = no limit)."""
        st = st or get_settings()
        open_pos = self.open_positions(mode)
        per_coin = {}
        for p in open_pos:
            per_coin[p.symbol] = per_coin.get(p.symbol, 0.0) + p.cost_usd
        with session() as s:
            spent = sum(b.usd for b in s.scalars(select(BuyLog).where(BuyLog.mode == mode,
                                                                      BuyLog.ts >= now() - 86400)))
        coin_limit = {sym: float((st.get("coin_limits") or {}).get(sym, st["max_per_coin_usd"])) for sym in
                      dict.fromkeys(list(st["symbols"]) + list(per_coin))}
        return {"invested": sum(per_coin.values()), "per_coin": per_coin, "spent_24h": spent,
                "max_total": st["max_total_invested_usd"], "max_trade": st["max_per_trade_usd"],
                "max_daily": st["max_daily_spend_usd"], "coin_limit": coin_limit}

    @staticmethod
    def room(sym, sp) -> tuple[float, str]:
        """Most the bot may spend on `sym` right now, and which limit decides it."""
        caps = []
        if sp["max_trade"] > 0:
            caps.append((sp["max_trade"], "per-trade limit"))
        lim = sp["coin_limit"].get(sym, 0)
        if lim > 0:
            caps.append((lim - sp["per_coin"].get(sym, 0.0), f"{sym} limit"))
        if sp["max_total"] > 0:
            caps.append((sp["max_total"] - sp["invested"], "total invested limit"))
        if sp["max_daily"] > 0:
            caps.append((sp["max_daily"] - sp["spent_24h"], "daily spending limit"))
        if not caps:
            return float("inf"), ""
        amt, why = min(caps, key=lambda c: c[0])
        return max(0.0, amt), why

    def entries(self, st, preds):
        if not st.get("trading_enabled") or st.get("kill_switch"):
            return  # never opens a position while trading is paused or the kill switch is on, whoever calls it
        if st.get("lock_trading_until_proven", True):
            gate = brain.prediction_gate(st)  # predictions first: enough graded, real skill, honest confidence
            was = self.status.get("trading_locked")
            self.status["trading_locked"] = not gate["ok"]
            if not gate["ok"]:
                if was is not True:
                    log("Trading locked until predictions prove accurate: " + "; ".join(
                        f"{c['name']} {c['detail']}" for c in gate["checks"] if not c["ok"]), "warn")
                return  # exits, stops and targets still run; only new buys wait
            if was is True:
                log("Predictions proved accurate: trading unlocked", "trade")
        mode = st["mode"]
        with self.lock:
            open_pos = self.open_positions(mode)
            held = {p.symbol for p in open_pos}
            slots = st["max_open_positions"] - len(open_pos)
            if slots <= 0:
                return
            thr = st["entry_threshold"]
            cands = sorted([(sym, d) for sym, d in preds.items() if sym not in held and d["prob"] >= thr],
                           key=lambda x: -x[1]["prob"])
            if not cands:
                return
            try:
                acct = self.account(mode, max_age=0)  # fresh numbers from Alpaca before sizing
            except Exception as e:
                log(f"Couldn't read the Alpaca {mode} account: {e}", "error")
                return
            eq, cash = acct["equity"], acct["buying_power"]
            sp = self.spending(mode, st)
            for sym, d in cands[:slots]:
                try:
                    ask = get_prices([sym], "ask").get(sym)
                except Exception:
                    ask = None
                if not ask or abs(ask / d["price"] - 1) > st["max_quote_deviation"]:
                    reality.event("quote_mismatch", f"ask {ask} vs predicted-at price {d['price']:.6g} — price moved or "
                                  f"the quote is bad", sym, action="skipped_order")
                    continue
                meta = brain.meta_prob(d["features"], d["prob"]) if st["use_meta_filter"] else None
                explore = False
                if meta is not None and meta < 0.45:
                    # paper keeps a little exploration so the bot can find out whether it has improved
                    if mode == "paper" and random.random() < 0.2:
                        explore = True
                        log(f"{sym}: trade-history model says setups like this lose (meta {meta:.2f}) — taking a "
                            f"half-size exploration trade on paper to keep learning")
                    else:
                        log(f"Skipped {sym}: trade-history model says setups like this lose (meta {meta:.2f})")
                        continue
                conf = float(np.clip(0.5 + (d["prob"] - thr) / 0.15, 0.5, 1.0))
                meta_mult = float(np.clip(meta / 0.5, 0.6, 1.3)) if meta is not None else 1.0
                usd = min(eq * st["max_position_pct"] * conf * meta_mult * (0.5 if explore else 1.0), cash * 0.98)
                room, why = self.room(sym, sp)
                if usd > room:
                    if room < 10:
                        reality.event("spending_limit", f"{why} reached (${room:.2f} left) — no buy", sym,
                                      action="skipped_order", quiet_secs=4 * 3600)
                        continue
                    log(f"{sym}: buy trimmed from ${usd:.2f} to ${room:.2f} by the {why}")
                    usd = room
                if usd < 10:
                    continue
                try:
                    fill = self.broker(mode).buy(sym, usd)
                except Exception as e:
                    log(f"Buy {sym} failed: {e}", "error")
                    continue
                atr = d["features"].get("atr") or fill["price"] * 0.02
                with session() as s:
                    s.add(Position(symbol=sym, mode=mode, qty=fill["qty"], entry_price=fill["price"],
                                   entry_order_id=fill.get("order_id"), entry_slippage=fill.get("slippage"),
                                   entry_fee=fill["fee"], cost_usd=fill["cost"],
                                   stop=fill["price"] - st["stop_atr_mult"] * atr,
                                   take_profit=fill["price"] + st["tp_atr_mult"] * atr,
                                   peak_price=fill["price"],
                                   exit_due_ts=now() + st["horizon_bars"] * tf_seconds(st["timeframe"]),
                                   prediction_id=d["prediction_id"], prob=d["prob"], meta_prob=meta,
                                   features=d["features"]))
                cash -= fill["cost"]
                sp["invested"] += fill["cost"]
                sp["per_coin"][sym] = sp["per_coin"].get(sym, 0.0) + fill["cost"]
                sp["spent_24h"] += fill["cost"]
                with session() as s:
                    s.add(BuyLog(mode=mode, symbol=sym, usd=fill["cost"]))
                self._acct.pop(mode, None)
                log(f"[{mode.upper()}] BUY {sym} ${fill['cost']:.2f} @ {fill['price']:.6g} "
                    f"(p={d['prob']:.2f}{'' if meta is None else f', meta={meta:.2f}'})", "trade")

    def close_position(self, pos_id: int, reason: str):
        with self.lock:
            with session() as s:
                p = s.get(Position, pos_id)
                if p is None:
                    return None
                snap = {c: getattr(p, c) for c in ("id", "symbol", "mode", "qty", "entry_price", "entry_ts",
                                                   "entry_fee", "cost_usd", "prob", "meta_prob", "features",
                                                   "entry_order_id", "entry_slippage")}
            fill = self.broker(snap["mode"]).sell(snap["symbol"], snap["qty"])
            frac = min(1.0, fill["qty"] / snap["qty"]) if snap["qty"] else 1.0
            full = frac >= 0.99  # rounding to the size increment leaves dust; treat as closed
            if full:
                frac = 1.0
            cost_part, fee_part = snap["cost_usd"] * frac, snap["entry_fee"] * frac
            pnl = fill["proceeds"] - cost_part
            with session() as s:
                s.add(Trade(symbol=snap["symbol"], mode=snap["mode"], qty=fill["qty"],
                            entry_price=snap["entry_price"], exit_price=fill["price"], entry_ts=snap["entry_ts"],
                            fees=fee_part + fill["fee"], pnl=pnl, pnl_pct=pnl / cost_part,
                            reason=reason if full else f"{reason} (partial)", prob=snap["prob"],
                            meta_prob=snap["meta_prob"], features=snap["features"],
                            entry_order_id=snap["entry_order_id"], exit_order_id=fill.get("order_id"),
                            entry_slippage=snap["entry_slippage"], exit_slippage=fill.get("slippage"),
                            fee_pending=bool(fill.get("fee_pending"))))
                p = s.get(Position, pos_id)
                if p and full:
                    s.delete(p)
                elif p:  # order only partly filled: keep the rest open, retried next tick
                    p.qty -= fill["qty"]
                    p.cost_usd -= cost_part
                    p.entry_fee -= fee_part
                    p.stop = PENDING_EXIT  # manage_stops sells the rest on the next 30s tick
            log(f"[{snap['mode'].upper()}] SELL {snap['symbol']} @ {fill['price']:.6g} ({reason}"
                f"{'' if full else f', partial {frac * 100:.0f}% — rest stays open'}) "
                f"PnL ${pnl:+.2f} ({pnl / cost_part * 100:+.2f}%)", "trade")
        self._acct.pop(snap["mode"], None)
        brain.refit_meta()  # every closed trade is a lesson
        return pnl

    def close_all(self, reason="manual close all"):
        for p in self.open_positions():
            try:
                self.close_position(p.id, reason)
            except Exception as e:
                log(f"Close {p.symbol} failed: {e}", "error")

    def manage_stops(self, st):
        positions = self.open_positions()
        if not positions:
            return
        try:
            prices = get_prices(list({p.symbol for p in positions}))
        except Exception as e:
            log(f"Price check failed: {e!r}", "warn")
            return
        for p in positions:
            px = prices.get(p.symbol)
            if px is None:
                continue
            if not reality.quote_is_sane(p.symbol, px, load_candles(p.symbol, "1h", limit=3)):
                reality.event("bad_quote", f"live quote {px:.6g} is >15% from the last candle — not acting on it",
                              p.symbol, action="ignored_quote")
                continue
            reason = None
            if p.stop >= PENDING_EXIT:
                reason = "finishing partial exit"
            elif px <= p.stop:
                reason = "stop loss"
            elif px >= p.take_profit:
                reason = "take profit"
            if reason:
                try:
                    self.close_position(p.id, reason)
                except Exception as e:
                    log(f"Exit {p.symbol} failed: {e}", "error")
                continue
            if st["trailing_stop"] and px > (p.peak_price or p.entry_price):
                atr = (p.features or {}).get("atr") or p.entry_price * 0.02
                with session() as s:
                    q = s.get(Position, p.id)
                    if q:
                        q.peak_price = px
                        q.stop = max(q.stop, px - st["stop_atr_mult"] * atr)

    def signal_exits(self, st, preds):
        for p in self.open_positions():
            reason = None
            if now() >= (p.exit_due_ts or 0):
                reason = "horizon reached"
                d = preds.get(p.symbol)
                if d and d["prob"] >= st["entry_threshold"]:  # still bullish -> roll forward
                    with session() as s:
                        q = s.get(Position, p.id)
                        q.exit_due_ts = now() + st["horizon_bars"] * tf_seconds(st["timeframe"])
                    continue
            elif p.symbol in preds and preds[p.symbol]["prob"] < st["exit_threshold"]:
                reason = "signal turned bearish"
            if reason:
                try:
                    self.close_position(p.id, reason)
                except Exception as e:
                    log(f"Exit {p.symbol} failed: {e}", "error")

    # ---------- Alpaca sync ----------
    def sync_with_alpaca(self, st):
        mode = st["mode"]
        try:
            acct = self.account(mode, max_age=0)
        except Exception as e:
            self.status["account"] = {"error": str(e)}
            log(f"Alpaca {mode} account unavailable: {e}", "warn")
            return
        self.status["account"] = acct
        if not self.symbols_checked:
            self.check_symbols(st)
        self.sync_costs(st, acct)
        self.reconcile_positions(mode)
        if time.time() - self.last_fee_sync > 3600:
            self.reconcile_fees(mode)
            self.last_fee_sync = time.time()

    def check_symbols(self, st):
        """Trade only coins Alpaca lists as tradable for this account."""
        try:
            tradable = set(self.broker(st["mode"]).tradable_symbols())
        except Exception as e:
            log(f"Couldn't read Alpaca's tradable crypto list: {e}", "warn")
            return
        self.symbols_checked = True
        self.status["tradable"] = sorted(tradable)
        keep = [x for x in st["symbols"] if x in tradable]
        dropped = [x for x in st["symbols"] if x not in tradable]
        if dropped and keep:
            set_setting("symbols", keep)
            log(f"Removed coins Alpaca doesn't offer as tradable: {', '.join(dropped)}", "warn")
        log(f"Alpaca lists {len(tradable)} tradable USD crypto pairs; bot trades {', '.join(keep or st['symbols'])}")

    def sync_costs(self, st, acct):
        """Trading costs the model learns with come from Alpaca: the account's fee tier and the measured spread."""
        changes = {}
        if acct.get("taker_fee") is not None and abs(acct["taker_fee"] - st["fee_rate"]) > 1e-9:
            changes["fee_rate"] = acct["taker_fee"]
        hs = measured_half_spread()
        fill_slip = self.realized_slippage(st["mode"])
        if fill_slip is not None:  # what the bot's own Alpaca fills actually cost beats a quote-based guess
            hs = max(hs or 0.0, fill_slip)
        if hs is not None:
            hs = round(hs, 5)
            if abs(hs - st["slippage"]) > max(0.0001, 0.25 * st["slippage"]):
                changes["slippage"] = hs
        if not changes:
            return
        for k, v in changes.items():
            set_setting(k, v)
        tier = acct.get("crypto_tier")
        log(f"Costs from Alpaca: {', '.join(f'{k}={v:.5f}' for k, v in changes.items())}"
            f"{f' (crypto fee tier {tier})' if 'fee_rate' in changes else ''}")
        new_cost = round_trip_cost(get_settings())
        if abs(new_cost - round_trip_cost(st)) > 0.001 and brain.model is not None and not brain.training:
            log("Trading cost changed meaningfully — retraining so labels match what Alpaca really charges", "warn")
            threading.Thread(target=brain.train, kwargs={"reason": "costs updated from Alpaca"}, daemon=True).start()

    def realized_slippage(self, mode, n=60):
        """Median slippage of the bot's recent Alpaca fills vs the mid price when it decided to trade."""
        with session() as s:
            rows = s.execute(select(Trade.entry_slippage, Trade.exit_slippage).where(Trade.mode == mode)
                             .order_by(Trade.id.desc()).limit(n)).all()
        vals = [v for r in rows for v in r if v is not None]
        if len(vals) < 10:
            return None
        vals.sort()
        med = vals[len(vals) // 2]
        self.status["fill_slippage"] = {"median": med, "n": len(vals)}
        return max(0.0, med)

    def reconcile_positions(self, mode):
        """Alpaca's positions are the truth. If the user (or anything else) sold some or all of a coin on Alpaca,
        the bot's record follows; full exits are booked from Alpaca's actual sell fills."""
        try:
            alp = self.broker(mode).positions()
        except Exception as e:
            log(f"Couldn't read Alpaca positions: {e}", "warn")
            return
        self.status["alpaca_positions"] = alp
        relearn = False
        for p in self.open_positions(mode):
            held = alp.get(p.symbol, {}).get("qty", 0.0)
            if held >= p.qty * 0.995:
                continue
            if held > 1e-12:  # partially sold outside the bot
                with session() as s:
                    q = s.get(Position, p.id)
                    frac = held / q.qty
                    q.cost_usd *= frac
                    q.entry_fee *= frac
                    q.qty = held
                log(f"{p.symbol}: Alpaca shows {held} held (bot had {p.qty}) — position size synced to Alpaca", "warn")
                continue
            fill = None
            try:
                fill = self.broker(mode).sells_since(p.symbol, p.entry_ts - 60)
            except Exception as e:
                log(f"Couldn't look up {p.symbol} sell fills: {e}", "warn")
            with session() as s:
                if fill:
                    qty = min(fill["qty"], p.qty)
                    proceeds = qty * fill["price"]
                    pnl = proceeds - p.cost_usd
                    s.add(Trade(symbol=p.symbol, mode=mode, qty=qty, entry_price=p.entry_price,
                                exit_price=fill["price"], entry_ts=p.entry_ts, exit_ts=fill["ts"] or now(),
                                fees=p.entry_fee, pnl=pnl, pnl_pct=pnl / p.cost_usd if p.cost_usd else 0,
                                reason="closed outside bot", prob=p.prob, meta_prob=p.meta_prob,
                                features=p.features, entry_order_id=p.entry_order_id, fee_pending=True))
                    log(f"{p.symbol} was sold outside the bot on Alpaca @ {fill['price']:.6g} — booked PnL ${pnl:+.2f}",
                        "warn")
                    relearn = True
                else:
                    log(f"{p.symbol} position is gone from Alpaca and no sell fill was found — dropped from the "
                        f"bot's records without booking a trade", "warn")
                q = s.get(Position, p.id)
                if q:
                    s.delete(q)
        if relearn:
            brain.refit_meta()

    def reconcile_fees(self, mode):
        """Attach the USD fees Alpaca actually charged (CFEE activities, posted end of day) to closed trades.
        Buy-side fees are already exact: Alpaca takes them in the coin, so they show up as fewer coins received."""
        with session() as s:
            pending = s.scalars(select(Trade).where(Trade.mode == mode, Trade.fee_pending.is_(True))).all()
            if not pending:
                return
            oldest = min(t.exit_ts for t in pending)
            try:
                acts = self.broker(mode).fee_activities(after=oldest - 2 * 86400)
            except Exception as e:
                log(f"Couldn't read Alpaca fee activities: {e}", "warn")
                return
            used = set(get_setting(f"used_fee_ids_{mode}", []) or [])
            pool = {}
            for a in acts:
                amt = float(a.get("net_amount") or 0)
                if a["id"] in used or amt == 0:  # net_amount 0 = fee taken in coin (a buy) — already counted
                    continue
                sym = a.get("symbol", "")
                sym = sym if "/" in sym else f"{sym[:-3]}/{sym[-3:]}"
                pool.setdefault(sym, []).append((a["id"], a.get("date", ""), abs(amt)))
            matched = 0
            for t in sorted(pending, key=lambda t: t.exit_ts):
                day = datetime.fromtimestamp(t.exit_ts, tz=timezone.utc)
                days = {(day + timedelta(days=d)).strftime("%Y-%m-%d") for d in (-1, 0, 1)}
                cands = [c for c in pool.get(t.symbol, []) if c[1] in days and c[0] not in used]
                if cands:
                    fid, _, fee = cands[0]
                    used.add(fid)
                    t.fees = (t.fees or 0) + fee
                    t.pnl -= fee
                    t.pnl_pct = t.pnl / (t.qty * t.entry_price) if t.qty and t.entry_price else t.pnl_pct
                    t.fee_pending = False
                    matched += 1
                elif now() - t.exit_ts > 3 * 86400:
                    t.fee_pending = False  # Alpaca never posted a USD fee for it (e.g. paper) — nothing charged
            set_setting(f"used_fee_ids_{mode}", sorted(used)[-2000:])
        if matched:
            log(f"Attached {matched} Alpaca-charged sell fee(s) to closed trades — re-learning from the corrected results")
            brain.refit_meta()

    # ---------- safety ----------
    def snapshot_equity(self, st):
        """Equity history comes from Alpaca's portfolio history; snapshots are kept only for the offline simulator."""
        if config.DATA_SOURCE != "synthetic":
            return
        with session() as s:
            last = s.scalars(select(EquitySnapshot).order_by(EquitySnapshot.id.desc())).first()
        if last and now() - last.ts < 600:
            return
        a = self.account(st["mode"], max_age=0)
        with session() as s:
            s.add(EquitySnapshot(mode=st["mode"], equity=a["equity"], cash=a["cash"]))
        day = now() // 86400
        if get_setting("sim_day") != day:
            set_setting("sim_day", day)
            set_setting("sim_last_equity", a["equity"])

    def check_daily_loss(self, st):
        """Kill switch: Alpaca equity now vs Alpaca's last_equity (previous close)."""
        if st["kill_switch"]:
            return
        a = self.status.get("account") or {}
        eq, last = a.get("equity"), a.get("last_equity")
        if not eq or not last:
            return
        dd = eq / last - 1
        if dd <= -st["max_daily_loss_pct"]:
            set_setting("kill_switch", True)
            log(f"KILL SWITCH: Alpaca equity ${eq:,.2f} is {dd * 100:.2f}% below the previous close "
                f"(${last:,.2f}). New trades blocked until you reset it.", "error")


engine = Engine()
