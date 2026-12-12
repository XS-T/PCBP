"""Trading engine: the bot's decision loop.

Per symbol:
  1. maintain a rolling window of bars (memory-persisted)
  2. build features, predict next-horizon return with the online model
  3. pass the intention through the risk gate
  4. execute via the broker (paper or Alpaca paper)
  5. when the horizon matures, compare prediction vs actual and LEARN

Learning never depends on GLM assist. GLM only proposes bounded
hyperparameter tweaks which are clamped and applied at safe intervals.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from dataclasses import asdict

from .config import BAR_INTERVALS, BotConfig, TradingMode
from .features import FEATURE_DIM, Bar, build_features
from .mtf import MTF_DIM, TIMEFRAMES, MultiTimeframe
from .memory import Memory
from .model import OnlineModel
from .neural import NeuralOnlineModel
from .risk import RiskGate, TradeIntention


class BrokerProto(Protocol):
    def get_account(self) -> Any: ...
    def submit_order(self, symbol: str, qty: float, side: str, *args: Any, **kw: Any) -> dict: ...
    def close_position(self, symbol: str) -> dict: ...


@dataclass
class PendingPrediction:
    symbol: str
    ts: float
    features: list[float]
    predicted_return: float
    price_at_predict: float
    matures_at: float
    horizon_bars: int
    action: str = ""          # what the bot did on this bar (buy, hold, locked, vetoed…), for the predictions log
    threshold: float = 0.0    # the trade gate's threshold at the time (-1 = no edge yet, i.e. infinite)


@dataclass
class EngineStats:
    iterations: int = 0
    trades: int = 0
    learning_updates: int = 0
    vetoed: int = 0
    last_action: str = "startup"


class TradingEngine:
    def __init__(
        self,
        config: BotConfig,
        broker: BrokerProto,
        glm_client: Any | None = None,
        now: float | None = None,
        persist_interval: int | None = None,
    ) -> None:
        self.cfg = config
        self.broker = broker
        self.glm = glm_client
        # F5: pass data_dir so the kill-switch latch persists across restarts
        self.risk = RiskGate(config, data_dir=config.data_dir)
        self.now = now if now is not None else time.time()
        self.stats = EngineStats()
        self.pending: list[PendingPrediction] = []
        # Persist every N bars instead of every bar. None/1 = every bar
        # (production default: survive a crash with at most one bar of loss).
        # Benchmarks set this high: backtests are reproducible from seeds,
        # so per-bar fsync is pure overhead there.
        self.persist_interval = max(1, persist_interval) if persist_interval else 1
        # Set by the control API (pcbp.control): while paused the bot keeps predicting and LEARNING from every
        # matured prediction, but places no orders.
        self.trading_paused = False
        self._persist_counter = 0
        self.open_trades: dict[str, dict] = {}   # entry of each open bot position (for trade lessons)
        self._locked: dict[str, bool] = {}       # last journaled lock state per coin
        # for the dashboard: graded predictions and equity samples, buffered and written at the persist step
        self.graded: dict[str, list[dict]] = {}
        self.last_decision: dict[str, dict] = {}
        self.equity_points: list[dict] = []
        self._last_equity_ts = 0.0
        # inputs: its own bars' 12 features, plus the multi-timeframe view (5m..1d) when on
        self.n_inputs = FEATURE_DIM + (MTF_DIM if config.multi_timeframe else 0)
        self.mtf: dict[str, MultiTimeframe] = {}

        self.memories: dict[str, Memory] = {}
        self.models: dict[str, OnlineModel] = {}
        self.windows: dict[str, list[Bar]] = {}
        for sym in config.symbols:
            mem = Memory(config.data_dir, sym)
            self.memories[sym] = mem
            # an existing checkpoint of the other kind is backed up and migrated (see Memory.load_model)
            model = mem.load_model(config.model_type, tuple(config.nn_hidden), self.n_inputs)
            if model is None:
                kw = dict(learning_rate=config.learning_rate, lr_decay=config.learning_rate_decay,
                          l2_reg=config.l2_reg, n_features=self.n_inputs)
                model = (NeuralOnlineModel(hidden=tuple(config.nn_hidden), **kw) if config.model_type == "neural"
                         else OnlineModel(**kw))
                model.n_linear = FEATURE_DIM  # the multi-timeframe inputs go to the network only
            self.models[sym] = model
            self.windows[sym] = [Bar.from_dict(d) for d in mem.load_window()]
            self.mtf[sym] = MultiTimeframe.from_dict(mem.load_mtf(), self._horizon_seconds())
            for b in self.windows[sym]:  # rebuild anything newer than the saved view from the saved bars
                self.mtf[sym].add_bar(b.ts, b.open, b.high, b.low, b.close, b.volume)
            entry = mem.load_open_trade()
            if entry is not None:
                self.open_trades[sym] = entry
            # restore unmatured predictions so restarts keep their learning signal
            for pd in mem.load_pending():
                try:
                    self.pending.append(PendingPrediction(**pd))
                except TypeError:
                    continue

    # ------------------------------------------------------------------
    def on_bar(self, symbol: str, bar: Bar) -> dict[str, Any]:
        """Process one incoming bar: learn from matured predictions, then act."""
        # F2 defense-in-depth: reject non-finite bars even when constructed
        # directly by a library caller (Bar.from_dict already refuses them).
        if not (
            math.isfinite(bar.ts)
            and math.isfinite(bar.open)
            and math.isfinite(bar.high)
            and math.isfinite(bar.low)
            and math.isfinite(bar.close)
            and math.isfinite(bar.volume)
        ):
            self.memories.setdefault(symbol, Memory(self.cfg.data_dir, symbol)).append_journal(
                {"type": "bad_bar", "symbol": symbol, "close": str(bar.close)}
            )
            return {
                "symbol": symbol,
                "events": ["bad_bar"],
                "action": "rejected_nonfinite_bar",
            }
        self.stats.iterations += 1
        window = self.windows.setdefault(symbol, [])
        window.append(bar)
        if self.cfg.multi_timeframe:
            self.mtf.setdefault(symbol, MultiTimeframe(self._horizon_seconds())).add_bar(
                bar.ts, bar.open, bar.high, bar.low, bar.close, bar.volume)
        if len(window) > 600:
            del window[: len(window) - 600]

        events: list[str] = []

        # 1) learn from matured predictions
        matured = self._mature_predictions(symbol, bar)
        for _ in matured:
            self.stats.learning_updates += 1
            events.append("learn")

        # 2) predict + act
        action = self._predict_and_trade(symbol, bar)
        events.append(action["action"])

        # 3) persist memory (model, window, and unmatured predictions)
        self._persist_counter += 1
        if self._persist_counter >= self.persist_interval:
            self._persist_counter = 0
            mem = self.memories[symbol]
            mem.save_window([b.__dict__ for b in window])
            if self.cfg.multi_timeframe and symbol in self.mtf:
                mem.save_mtf(self.mtf[symbol].to_dict())
            mem.save_model(self.models[symbol])
            mem.save_pending(
                [asdict(p) for p in self.pending if p.symbol == symbol]
            )
            self.flush_logs()

        self.stats.last_action = action["action"]
        return {"symbol": symbol, "events": events, **action}

    # ------------------------------------------------------------------
    def _mature_predictions(self, symbol: str, bar: Bar) -> list[dict]:
        model = self.models[symbol]
        out: list[dict] = []
        keep: list[PendingPrediction] = []
        for p in self.pending:
            if p.symbol == symbol and bar.ts >= p.matures_at:
                actual = math.log(max(bar.close, 1e-12) / max(p.price_at_predict, 1e-12))
                # model.update skips non-finite inputs (F2); a None result
                # means the entry was unusable — drop it either way.
                res = model.update(self._inputs(p.features, model), actual)
                if res is not None:
                    out.append({**res, "symbol": symbol})
                    thr = p.threshold
                    self.graded.setdefault(symbol, []).append({
                        "ts": p.ts, "at": bar.ts, "pred": p.predicted_return, "actual": actual, "hit": res["hit"],
                        "price": p.price_at_predict, "price_out": bar.close, "action": p.action,
                        "thr": None if (thr < 0 or not math.isfinite(thr)) else thr})
            else:
                keep.append(p)
        self.pending = keep
        return out

    # ------------------------------------------------------------------
    def _predict_and_trade(self, symbol: str, bar: Bar) -> dict[str, Any]:
        """Predict and act, then note what was decided (on the pending prediction and for the dashboard)."""
        n_before = len(self.pending)
        res = self._predict_and_trade_inner(symbol, bar)
        if len(self.pending) > n_before:
            thr, gate = self.effective_threshold(symbol)
            p = self.pending[-1]
            p.action, p.threshold = str(res.get("action", "")), (float(thr) if math.isfinite(thr) else -1.0)
            self.last_decision[symbol] = {
                "ts": bar.ts, "price": bar.close, "predicted_return": p.predicted_return, "action": p.action,
                "threshold": None if math.isinf(thr) else thr, "gate": gate, "reasons": res.get("reasons") or []}
        return res

    def flush_logs(self) -> None:
        """Write buffered graded predictions and equity samples (called at the persist step and on exit)."""
        for sym, rows in self.graded.items():
            if rows:
                self.memories[sym].append_predictions(rows)
                rows.clear()
        if self.equity_points and self.memories:
            next(iter(self.memories.values())).append_equity(self.equity_points)
            self.equity_points.clear()

    def _predict_and_trade_inner(self, symbol: str, bar: Bar) -> dict[str, Any]:
        model = self.models[symbol]
        window = self.windows[symbol]
        feats = build_features(window)
        if feats is None:
            return {"action": "warmup", "predicted_return": 0.0}
        if self.cfg.multi_timeframe:  # the same market on 5m, 15m, 1h, 4h and 1d candles, closed ones only
            mtf = self.mtf.setdefault(symbol, MultiTimeframe(self._horizon_seconds()))
            feats = np.r_[feats, mtf.features(bar.ts + self._horizon_seconds())]

        pred = model.predict(feats)
        horizon_seconds = self._horizon_seconds()
        self.pending.append(
            PendingPrediction(
                symbol=symbol,
                ts=bar.ts,
                features=feats.tolist(),
                predicted_return=pred,
                price_at_predict=bar.close,
                matures_at=bar.ts + horizon_seconds * self.cfg.horizon_bars,
                horizon_bars=self.cfg.horizon_bars,
            )
        )

        if self.trading_paused:
            return {"action": "paused", "predicted_return": pred}

        try:
            acct = self.broker.get_account()
        except Exception:
            acct = None
        if acct is None:
            return {"action": "no_account", "predicted_return": pred}

        self.risk.observe_equity(acct.equity)
        if bar.ts - self._last_equity_ts >= 300 and math.isfinite(acct.equity):
            self._last_equity_ts = bar.ts
            self.equity_points.append({"ts": bar.ts, "equity": acct.equity, "cash": getattr(acct, "cash", None)})
        position = acct.position(symbol)
        open_positions = sum(1 for q in acct.positions.values() if q > 1e-9)

        qty, side = self._decide(symbol, pred, acct.equity, position, bar.close, open_positions)
        if side is None:
            return {"action": "hold", "predicted_return": pred}
        if side == "buy":
            unlocked, why = self.trading_unlocked(symbol)
            if not unlocked:
                return {"action": "locked", "predicted_return": pred, "reasons": why}

        intention = TradeIntention(
            symbol=symbol,
            side=side,
            qty=qty,
            price=bar.close,
            predicted_return=pred,
            confidence=abs(pred),
        )
        verdict = self.risk.evaluate(intention, acct.equity, position, open_positions)
        if not verdict.allowed:
            self.stats.vetoed += 1
            self.memories[symbol].append_journal(
                {
                    "type": "veto",
                    "symbol": symbol,
                    "predicted_return": pred,
                    "reasons": verdict.reasons,
                }
            )
            return {
                "action": "vetoed",
                "predicted_return": pred,
                "reasons": verdict.reasons,
            }

        order = self.broker.submit_order(symbol, qty, side)
        self.stats.trades += 1
        if side == "buy":
            self.open_trades[symbol] = {"features": feats.tolist(), "price": bar.close, "ts": bar.ts,
                                        "predicted_return": pred}
            self.memories[symbol].save_open_trade(self.open_trades[symbol])
        else:
            self.record_exit(symbol, bar.close, "signal", position_after=max(position - qty, 0.0), ts=bar.ts)
        self.memories[symbol].append_journal(
            {
                "type": "trade",
                "symbol": symbol,
                "side": side,
                "qty": qty,
                "price": bar.close,
                "predicted_return": pred,
                "mode": getattr(acct, "mode", "paper"),
            }
        )
        return {"action": f"{side}", "qty": qty, "predicted_return": pred, "order": order}

    # ------------------------------------------------------------------
    @staticmethod
    def _inputs(features, model) -> np.ndarray:
        """Saved features from before the multi-timeframe view was added get its inputs as 0 (no opinion)."""
        x = np.asarray(features, dtype=float)
        if len(x) < model.n_features:
            x = np.r_[x, np.zeros(model.n_features - len(x))]
        return x

    def seed_mtf(self, symbol: str, fetch) -> dict:
        """Fill the slow candle sizes from Alpaca at start (fetch(timeframe, start) -> bar dicts), so 1h, 4h and
        1d don't need days or weeks of 1-minute bars to warm up."""
        names = {"5m": "5Min", "15m": "15Min", "1h": "1Hour", "4h": "4Hour", "1d": "1Day"}
        out, view = {}, self.mtf.setdefault(symbol, MultiTimeframe(self._horizon_seconds()))
        now = time.time()
        for tf, sec in TIMEFRAMES.items():
            try:
                rows = fetch(names[tf], now - 125 * sec)
                done = [r for r in rows if float(r.get("t", r.get("ts", 0))) + sec <= now]  # closed candles only
                out[tf] = view.seed(tf, done)
            except Exception as e:  # noqa: BLE001  (a size that can't be fetched just warms up from live bars)
                out[tf] = f"failed: {type(e).__name__}"
        return out

    def trading_unlocked(self, symbol: str) -> tuple[bool, list[str]]:
        """Predictions first: may this coin open new positions? Records every change in the journal."""
        if not self.cfg.lock_trading_until_proven:
            return True, []
        st = self.models[symbol].stats
        n = st.directional_hits + st.directional_misses
        why = []
        if n < self.cfg.unlock_min_outcomes:
            why.append(f"{n} of {self.cfg.unlock_min_outcomes} graded predictions")
        if st.recent_total < min(st.rolling_window, 50) or st.rolling_accuracy < self.cfg.unlock_min_accuracy:
            why.append(f"recent direction accuracy {st.rolling_accuracy:.1%} (needs {self.cfg.unlock_min_accuracy:.0%})")
        if n and st.directional_accuracy <= 0.5:
            why.append(f"overall direction accuracy {st.directional_accuracy:.1%} (needs above 50%)")
        ok = not why
        if self._locked.get(symbol) != (not ok):
            self._locked[symbol] = not ok
            self.memories[symbol].append_journal({"type": "trading_unlocked" if ok else "trading_locked",
                                                  "symbol": symbol, "reasons": why,
                                                  "rolling_accuracy": st.rolling_accuracy, "outcomes": n})
        return ok, why

    def record_exit(self, symbol: str, price: float, reason: str, position_after: float = 0.0,
                    ts: float | None = None) -> dict | None:
        """A closed (or partly closed) bot position teaches the model: the features it saw at entry, labelled with
        the real round-trip result after fees on both sides."""
        entry = self.open_trades.get(symbol)
        if entry is None or not (math.isfinite(price) and price > 0):
            return None
        realized = math.log(price / entry["price"]) - 2.0 * self.cfg.fee_bps / 10_000.0
        lesson = None
        if self.cfg.learn_from_trades:
            lesson = self.models[symbol].learn_from_trade(self._inputs(entry["features"], self.models[symbol]),
                                                          realized, self.cfg.trade_lesson_weight)
        self.memories[symbol].append_journal({"type": "trade_lesson", "symbol": symbol, "reason": reason,
                                              "entry_price": entry["price"], "exit_price": price,
                                              "realized_return": realized, "learned": lesson is not None,
                                              "held_seconds": (ts if ts is not None else time.time()) - float(entry.get("ts", 0))})
        if position_after <= 1e-9:
            self.open_trades.pop(symbol, None)
            self.memories[symbol].save_open_trade(None)
        return lesson

    # ------------------------------------------------------------------
    def effective_threshold(self, symbol: str) -> tuple[float, str]:
        """Minimum |predicted return| a trade must clear for this symbol.

        Fee-aware gating (default on): with rolling directional accuracy p,
        the expected value of a round trip is (2p-1)*|pred| - fee_rt where
        fee_rt = 2*fee_bps/10_000. Requiring EV >= min_edge_margin gives

            |pred| >= (fee_rt + min_edge_margin) / (2p - 1)

        Consequences, all intentional:
        - while p <= 0.5 (no demonstrated edge) the bot does not trade at
          all (infinite threshold) — it just keeps learning;
        - a stronger rolling edge LOWERS the threshold (more activity),
          a weaker one raises it (less activity); the static
          confidence_threshold is always a floor.

        Returns (threshold, reason) so vetoes/logs say which gate fired.
        """
        base = self.cfg.confidence_threshold
        if not self.cfg.fee_aware_gating:
            return base, "static"
        model = self.models[symbol]
        st = model.stats
        if st.recent_total < self.cfg.gate_warmup_outcomes:
            # not enough evidence yet: fall back to the static threshold
            return base, "warmup"
        p = st.rolling_accuracy
        if p <= 0.5:
            return float("inf"), "no_edge"
        fee_rt = 2.0 * self.cfg.fee_bps / 10_000.0
        needed = (fee_rt + self.cfg.min_edge_margin) / (2.0 * p - 1.0)
        return max(base, needed), "adaptive"

    # ------------------------------------------------------------------
    def _decide(
        self,
        symbol: str,
        pred: float,
        equity: float,
        position: float,
        price: float,
        open_positions: int,
    ) -> tuple[float, "str | None"]:
        """Position sizing + direction from the prediction."""
        cfg = self.cfg
        # F2 guard: a non-finite prediction (NaN/Inf) must never trade —
        # NaN bypasses plain comparisons and would force-liquidate.
        if not math.isfinite(pred) or not math.isfinite(price) or price <= 0:
            return 0.0, None
        threshold, _gate_reason = self.effective_threshold(symbol)
        if abs(pred) < threshold:
            return 0.0, None
        budget = equity * cfg.max_position_fraction
        qty = budget / max(price, 1e-9)
        if pred > 0:
            if position > 1e-9:
                return 0.0, None  # already long, hold
            return qty, "buy"
        else:
            if position <= 1e-9:
                return 0.0, None  # nothing to sell / close
            return min(position, qty), "sell"
    # ------------------------------------------------------------------
    def _horizon_seconds(self) -> float:
        return BAR_INTERVALS.get(self.cfg.bar_interval, 60.0)

    # ------------------------------------------------------------------
    def accuracy_report(self) -> dict:
        per_symbol = {s: m.accuracy_report(self.cfg.accuracy_target) for s, m in self.models.items()}
        total_hits = sum(r["n_outcomes"] for r in per_symbol.values())
        agg_acc = (
            sum(r["directional_accuracy"] * r["n_outcomes"] for r in per_symbol.values()) / total_hits
            if total_hits
            else 0.0
        )
        return {
            "aggregate_directional_accuracy": round(agg_acc, 4),
            "target": self.cfg.accuracy_target,
            "meets_target": agg_acc >= self.cfg.accuracy_target,
            "per_symbol": per_symbol,
            "trades": self.stats.trades,
            "vetoed": self.stats.vetoed,
            "learning_updates": self.stats.learning_updates,
            "kill_switch": self.risk.state.kill_switch,
            "trade_gate": {
                s: {
                    "threshold": (
                        "inf" if math.isinf(t) else round(t, 6)
                    ),
                    "reason": reason,
                }
                for s, (t, reason) in (
                    (s, self.effective_threshold(s)) for s in self.models
                )
            },
        }

    # ------------------------------------------------------------------
    def performance_summary(self) -> dict:
        """Compact aggregate stats for external analysis (GLM assist).

        Contains only aggregate performance numbers — never keys,
        account ids, or raw positions.
        """
        per = self.accuracy_report()
        return {
            "aggregate_directional_accuracy": per["aggregate_directional_accuracy"],
            "target_accuracy": per["target"],
            "trades": per["trades"],
            "vetoed": per["vetoed"],
            "learning_updates": per["learning_updates"],
            "kill_switch": per["kill_switch"],
            "confidence_threshold": round(self.cfg.confidence_threshold, 6),
            "trade_gate": {
                s: v["reason"] for s, v in per["trade_gate"].items()
            },
            "horizon_bars": self.cfg.horizon_bars,
            "bar_interval": self.cfg.bar_interval,
            "symbols": [
                {
                    "symbol": s,
                    "directional_accuracy": r["directional_accuracy"],
                    "rolling_accuracy": r["rolling_accuracy"],
                    "n_outcomes": r["n_outcomes"],
                    "learning_rate": r["learning_rate"],
                    "l2_reg": r["l2_reg"],
                    "mae": r["mae"],
                }
                for s, r in per["per_symbol"].items()
            ],
        }

    # ------------------------------------------------------------------
    def apply_glm_advice(self, advice) -> list[str]:
        """Apply validated+clamped GLM advice to models. Returns notes."""
        applied: list[str] = []
        if advice is None or not getattr(advice, "ok", False):
            return applied
        if advice.suggested_lr_multiplier is not None:
            for m in self.models.values():
                m.lr = float(np.clip(m.lr * advice.suggested_lr_multiplier, 1e-5, 0.2))
            applied.append(f"lr x{advice.suggested_lr_multiplier}")
        if advice.suggested_l2 is not None:
            for m in self.models.values():
                m.l2_reg = float(np.clip(advice.suggested_l2, 1e-6, 1e-1))
            applied.append(f"l2={advice.suggested_l2}")
        if advice.suggested_confidence_threshold is not None:
            self.cfg.confidence_threshold = float(
                np.clip(advice.suggested_confidence_threshold, 5e-4, 1e-2)
            )
            applied.append(f"conf_thresh={advice.suggested_confidence_threshold}")
        if advice.regime:
            applied.append(f"regime={advice.regime}")
        return applied
