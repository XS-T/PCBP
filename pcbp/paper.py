"""Paper broker simulator.

Mirrors the AlpacaClient interface so the trading engine can run fully
offline (no keys, no network). Simulates fills at the given price with
a configurable spread/slippage so risk gates are exercised for real.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .alpaca import AccountState


class PaperBroker:
    """In-memory fill simulator used for tests and offline runs."""

    def __init__(self, starting_cash: float = 100_000.0, fee_bps: float = 5.0) -> None:
        self.starting_cash = starting_cash
        self.cash = starting_cash
        self.fee_bps = fee_bps
        self.positions: dict[str, float] = {}
        self.avg_price: dict[str, float] = {}
        self.orders: list[dict] = []
        self.last_prices: dict[str, float] = {}

    # ------------------------------------------------------------------
    def mark_price(self, symbol: str, price: float) -> None:
        # F2 fix: a NaN/Inf/negative mark would poison equity, fills and
        # the drawdown kill switch — never accept it.
        if not math.isfinite(price) or price <= 0:
            return
        self.last_prices[symbol] = price

    @property
    def equity(self) -> float:
        total = 0.0
        for sym, qty in self.positions.items():
            px = self.last_prices.get(sym)
            if px is not None:
                total += qty * px
        return self.cash + total

    # ------------------------------------------------------------------
    def get_account(self) -> AccountState:
        return AccountState(
            equity=self.equity,
            cash=self.cash,
            buying_power=self.cash * 2,
            positions={k: v for k, v in self.positions.items()},
            mode="paper",
        )

    # ------------------------------------------------------------------
    def submit_order(self, symbol: str, qty: float, side: str, **kwargs: Any) -> dict:
        if not math.isfinite(qty) or qty <= 0:
            raise ValueError("qty must be a positive finite number")
        px = self.last_prices.get(symbol)
        if px is None or px <= 0:
            raise ValueError(f"no mark price for {symbol}; mark_price() first")
        fee = qty * px * self.fee_bps / 10_000.0
        if side == "buy":
            cost = qty * px + fee
            if cost > self.cash:
                raise ValueError(f"insufficient cash: need {cost:.2f}, have {self.cash:.2f}")
            self.cash -= cost
            self.positions[symbol] = self.positions.get(symbol, 0.0) + qty
            self.avg_price[symbol] = px
        elif side == "sell":
            held = self.positions.get(symbol, 0.0)
            if qty > held + 1e-9:
                raise ValueError(f"insufficient position: need {qty}, hold {held}")
            self.cash += qty * px - fee
            new_qty = held - qty
            if abs(new_qty) < 1e-9:
                new_qty = 0.0
            self.positions[symbol] = new_qty
        else:
            raise ValueError(f"invalid side {side!r}")
        order = {
            "symbol": symbol,
            "qty": qty,
            "side": side,
            "price": px,
            "fee": fee,
            "status": "filled",
        }
        self.orders.append(order)
        return order

    # ------------------------------------------------------------------
    def close_position(self, symbol: str) -> dict:
        held = self.positions.get(symbol, 0.0)
        if held <= 0:
            return {"status": "nothing_to_close"}
        return self.submit_order(symbol, held, "sell")
