"""Risk management gates.

Every trade intention passes through RiskGate before reaching the
broker. Any single violation vetoes the trade. The drawdown kill-switch
latches until a human resets it via CLI.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .config import BotConfig


@dataclass
class TradeIntention:
    symbol: str
    side: str            # "buy" | "sell"
    qty: float
    price: float         # reference price for sizing/value checks
    predicted_return: float
    confidence: float


@dataclass
class RiskVerdict:
    allowed: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class RiskState:
    peak_equity: float = 0.0
    kill_switch: bool = False
    kill_reason: str = ""
    open_positions: int = 0


class RiskGate:
    def __init__(self, config: BotConfig, data_dir: str | Path | None = None) -> None:
        self.cfg = config
        self.state = RiskState()
        # F5 fix: the kill switch must LATCH across restarts — previously
        # a restart gave a fresh RiskState, so "latches until human reset"
        # was untrue across processes. Restore persisted latch state.
        self.data_dir = data_dir
        if data_dir is not None:
            from .memory import Memory

            mem = Memory(data_dir, config.symbols[0] if config.symbols else "PCBP")
            saved = mem.load_risk_state()
            if saved:
                try:
                    self.state.peak_equity = float(saved.get("peak_equity", 0.0))
                    self.state.kill_switch = bool(saved.get("kill_switch", False))
                    self.state.kill_reason = str(saved.get("kill_reason", ""))
                except (TypeError, ValueError):
                    pass  # corrupted risk state: fail open to defaults

    def persist(self) -> None:
        """Atomically persist latch state so restarts cannot bypass it."""
        if self.data_dir is None:
            return
        from .memory import Memory

        mem = Memory(self.data_dir, self.cfg.symbols[0] if self.cfg.symbols else "PCBP")
        mem.save_risk_state(
            {
                "peak_equity": self.state.peak_equity,
                "kill_switch": self.state.kill_switch,
                "kill_reason": self.state.kill_reason,
            }
        )

    # ------------------------------------------------------------------
    def observe_equity(self, equity: float) -> None:
        # F2 guard: NaN equity (bad fill / bad mark) must not silently
        # reset the peak or disable the drawdown comparison.
        if not math.isfinite(equity) or equity < 0:
            return
        if equity > self.state.peak_equity:
            self.state.peak_equity = equity
        dd = 0.0
        if self.state.peak_equity > 0:
            dd = (self.state.peak_equity - equity) / self.state.peak_equity
        if dd >= self.cfg.max_drawdown_fraction and not self.state.kill_switch:
            self.state.kill_switch = True
            self.state.kill_reason = (
                f"drawdown {dd:.1%} >= {self.cfg.max_drawdown_fraction:.1%}"
            )
            self.persist()  # F5: latch must survive restarts

    def reset_kill_switch(self) -> None:
        self.state.kill_switch = False
        self.state.kill_reason = ""
        # clear the persisted latch too (F5): a restart after reset-kill
        # must not re-trip the old latch.
        if self.data_dir is not None:
            from .memory import Memory

            mem = Memory(self.data_dir, self.cfg.symbols[0] if self.cfg.symbols else "PCBP")
            mem.save_risk_state(
                {
                    "peak_equity": self.state.peak_equity,
                    "kill_switch": False,
                    "kill_reason": "",
                }
            )

    # ------------------------------------------------------------------
    def evaluate(self, t: TradeIntention, equity: float, position: float, open_positions: int) -> RiskVerdict:
        v = RiskVerdict(allowed=True)
        cfg = self.cfg

        if self.state.kill_switch:
            v.allowed = False
            v.reasons.append(f"kill switch active: {self.state.kill_reason}")
            return v

        if t.side not in ("buy", "sell"):
            v.allowed = False
            v.reasons.append(f"invalid side {t.side!r}")
            return v

        if t.qty <= 0 or t.price <= 0:
            v.allowed = False
            v.reasons.append("qty/price must be positive")
            return v

        if equity < cfg.min_equity:
            v.allowed = False
            v.reasons.append(f"equity {equity:.2f} < min {cfg.min_equity:.2f}")

        notional = t.qty * t.price
        max_notional = equity * cfg.max_position_fraction
        if notional > max_notional + 1e-9:
            v.allowed = False
            v.reasons.append(
                f"notional {notional:.2f} > {cfg.max_position_fraction:.0%} equity cap ({max_notional:.2f})"
            )

        if t.side == "buy" and open_positions >= cfg.max_open_positions and position <= 0:
            v.allowed = False
            v.reasons.append(
                f"open positions {open_positions} >= max {cfg.max_open_positions}"
            )

        if abs(t.predicted_return) < cfg.confidence_threshold:
            v.allowed = False
            v.reasons.append(
                f"|predicted return| {abs(t.predicted_return):.6f} < threshold "
                f"{cfg.confidence_threshold}"
            )

        return v
