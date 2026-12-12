"""Brokers share one interface so the engine doesn't care whether money is real.

AlpacaBroker("paper") — Alpaca's paper-trading account. Everything (capital, positions, fills, fees, equity
                        history) comes from Alpaca; the bot never invents balances.
AlpacaBroker("live")  — Alpaca live account, real money. Same code, different host + keys.
SimBroker             — local simulator, ONLY for DATA_SOURCE=synthetic (offline demo / tests, no Alpaca).
"""
import math
import time
import uuid
from datetime import datetime
from decimal import ROUND_DOWN, Decimal

from . import config
from .alpaca_client import TERMINAL, AlpacaClient, AlpacaError, pair_symbol, same_symbol
from .db import get_setting, get_settings, log, set_setting
from .market_data import get_price

# Alpaca crypto spot fee schedule (docs.alpaca.markets/us/docs/crypto-fees): tier -> (maker, taker)
ALPACA_CRYPTO_FEES = {1: (0.0015, 0.0025), 2: (0.0012, 0.0022), 3: (0.0010, 0.0020), 4: (0.0008, 0.0018),
                      5: (0.0005, 0.0015), 6: (0.0002, 0.0013), 7: (0.0002, 0.0012), 8: (0.0, 0.0010)}


MAX_ORDER_USD = 200_000  # Alpaca caps each crypto order at $200k notional


def _floor(x: float, inc: float) -> float:
    """Round DOWN to a multiple of the coin's quantity step (exact decimal math, no float drift)."""
    if inc <= 0:
        return x
    d, step = Decimal(str(x)), Decimal(str(inc))
    return float((d / step).to_integral_value(rounding=ROUND_DOWN) * step)


def _ts(s: str | None) -> int | None:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()) if s else None


class AlpacaBroker:
    def __init__(self, env: str):
        self.env = self.mode = env
        key, secret = config.alpaca_keys(env)
        self.api = AlpacaClient(key, secret, env)
        self._assets = {}

    # ---------- account data (all straight from Alpaca) ----------
    def account(self) -> dict:
        a = self.api.account()
        tier = a.get("crypto_tier")
        maker, taker = ALPACA_CRYPTO_FEES.get(int(tier) if tier else 1, ALPACA_CRYPTO_FEES[1])
        return {
            "env": self.env, "account": a.get("account_number"), "status": a.get("status"),
            "crypto_status": a.get("crypto_status"), "currency": a.get("currency"),
            "equity": float(a.get("equity") or 0), "last_equity": float(a.get("last_equity") or 0),
            "cash": float(a.get("cash") or 0),
            "buying_power": float(a.get("non_marginable_buying_power") or a.get("cash") or 0),
            "long_market_value": float(a.get("long_market_value") or 0),
            "crypto_tier": int(tier) if tier else None, "maker_fee": maker, "taker_fee": taker,
            "trading_blocked": bool(a.get("trading_blocked")), "account_blocked": bool(a.get("account_blocked")),
            "created_at": a.get("created_at"),
        }

    def check(self) -> dict:
        info = self.account()
        problems = []
        if info["status"] != "ACTIVE":
            problems.append(f"account status is {info['status']}")
        if info["crypto_status"] not in (None, "ACTIVE"):
            problems.append(f"crypto status is {info['crypto_status']} — crypto may not be enabled or available in your state")
        if info["trading_blocked"] or info["account_blocked"]:
            problems.append("account is blocked from trading")
        info["problems"] = problems
        return info

    def cash(self) -> float:
        return self.account()["buying_power"]

    def positions(self) -> dict:
        """{ 'BTC/USD': {...alpaca position...} } for crypto positions only."""
        out = {}
        for p in self.api.positions() or []:
            if p.get("asset_class") not in (None, "crypto"):
                continue
            sym = pair_symbol(p["symbol"])
            out[sym] = {"symbol": sym, "qty": float(p.get("qty") or 0),
                        "qty_available": float(p.get("qty_available") or p.get("qty") or 0),
                        "avg_entry_price": float(p.get("avg_entry_price") or 0),
                        "current_price": float(p.get("current_price") or 0),
                        "market_value": float(p.get("market_value") or 0),
                        "cost_basis": float(p.get("cost_basis") or 0),
                        "unrealized_pl": float(p.get("unrealized_pl") or 0),
                        "unrealized_plpc": float(p.get("unrealized_plpc") or 0)}
        return out

    def equity_history(self, days: int) -> list[dict]:
        if days < 30:  # Alpaca: intraday timeframes only for periods under 30 days
            h = self.api.portfolio_history(period=f"{max(1, days)}D", timeframe="1H")
        else:
            h = self.api.portfolio_history(period=f"{math.ceil(days / 30)}M", timeframe="1D")
        return [{"ts": t, "equity": e} for t, e in zip(h.get("timestamp") or [], h.get("equity") or []) if e]

    def recent_orders(self, limit=100):
        return self.api.orders("all", limit=limit)

    def fee_activities(self, after: int | None = None):
        return self.api.activities("CFEE", after=after)

    def sells_since(self, symbol: str, after: int) -> dict | None:
        """Sell fills for `symbol` after a timestamp — used when a position was closed outside the bot."""
        orders = self.api.orders("closed", limit=500, after=after) or []
        sells = [o for o in orders if same_symbol(o.get("symbol"), symbol) and o.get("side") == "sell"
                 and float(o.get("filled_qty") or 0) > 0]
        if not sells:
            return None
        qty = sum(float(o["filled_qty"]) for o in sells)
        value = sum(float(o["filled_qty"]) * float(o["filled_avg_price"]) for o in sells)
        return {"qty": qty, "price": value / qty, "value": value,
                "ts": max(_ts(o.get("filled_at")) or 0 for o in sells)}

    # ---------- orders ----------
    def _asset(self, symbol):
        if symbol not in self._assets:
            a = self.api.asset(symbol)
            if not a:
                raise RuntimeError(f"{symbol} is not an Alpaca crypto asset")
            self._assets[symbol] = a
        a = self._assets[symbol]
        if not a.get("tradable") or a.get("status") != "active":
            raise RuntimeError(f"{symbol} is not tradable on Alpaca right now")
        return a

    def tradable_symbols(self) -> list[str]:
        return sorted(a["symbol"] for a in self.api.crypto_assets() or []
                      if a.get("tradable") and a.get("status") == "active" and a["symbol"].endswith("/USD"))

    def _held(self, symbol) -> tuple[float, float]:
        p = self.api.position(symbol)
        if not p:
            return 0.0, 0.0
        return float(p.get("qty") or 0), float(p.get("qty_available") or p.get("qty") or 0)

    def _submit(self, symbol, side, qty):
        cid = f"bot-{uuid.uuid4()}"
        try:
            o = self.api.submit_order(symbol, side, qty=qty, client_order_id=cid)
        except AlpacaError as e:
            if e.status is not None:
                raise
            o = self.api.order_by_client_id(cid)  # network blip: did it land anyway? (never double-submit)
            if not o:
                raise
        return self._wait(o)

    def _close_all(self, symbol):
        o = self.api.close_position(symbol)
        return self._wait(o)

    def _wait(self, o, timeout=30):
        t0 = time.time()
        while o.get("status") not in TERMINAL and time.time() - t0 < timeout:
            time.sleep(1)
            o = self.api.order(o["id"])
        if o.get("status") not in TERMINAL:  # don't leave a half-done order working
            self.api.cancel_order(o["id"])
            time.sleep(1)
            o = self.api.order(o["id"])
        if float(o.get("filled_qty") or 0) <= 0:
            raise RuntimeError(f"{o.get('side')} {o.get('symbol')} did not fill (status {o.get('status')})")
        if o.get("status") != "filled":
            log(f"{o.get('side')} {o.get('symbol')} partly filled: {o.get('filled_qty')} of {o.get('qty')}", "warn")
        return o

    def buy(self, symbol: str, usd: float) -> dict:
        a = self._asset(symbol)
        inc = float(a.get("min_trade_increment") or 1e-8)
        min_size = float(a.get("min_order_size") or 0)
        ask, mid = get_price(symbol, side="ask"), get_price(symbol)
        usd = min(usd, MAX_ORDER_USD)
        qty = _floor(usd / (ask * 1.002), inc)  # small cushion so the fill stays inside buying power
        if qty <= 0 or qty < min_size:
            raise RuntimeError(f"${usd:.2f} is below Alpaca's minimum order ({min_size} {symbol.split('/')[0]})")
        before, _ = self._held(symbol)
        o = self._submit(symbol, "buy", qty)
        filled, px = float(o["filled_qty"]), float(o["filled_avg_price"])
        after, _ = self._held(symbol)
        received = min(after - before, filled) if after > before else filled
        fee = (filled - received) * px  # Alpaca takes the buy fee in the coin you receive
        log(f"[{self.env.upper()}] Alpaca BUY {symbol}: filled {filled} @ {px}, received {received} "
            f"(fee {filled - received:.8g} {symbol.split('/')[0]}), order {o['id']}")
        return {"qty": received, "price": px, "fee": fee, "cost": filled * px, "order_id": o["id"],
                "slippage": px / mid - 1}  # vs mid at decision time — learned as real execution cost

    def sell(self, symbol: str, qty: float) -> dict:
        a = self._asset(symbol)
        inc = float(a.get("min_trade_increment") or 1e-8)
        min_size = float(a.get("min_order_size") or 0)
        _, avail = self._held(symbol)
        if avail <= 0:
            raise RuntimeError(f"No {symbol} position on Alpaca to sell")
        mid = get_price(symbol)
        if qty >= avail * 0.995:
            # The bot owns (essentially) the whole position: let Alpaca close it, which also clears the
            # fee-sized dust that isn't a clean multiple of the coin's quantity step.
            o = self._close_all(symbol)
        else:
            q = _floor(min(qty, avail), inc)  # rounded DOWN to the step, so we never sell what we don't hold
            if q < min_size:
                raise RuntimeError(f"{q} {symbol} is below Alpaca's minimum order size {min_size}")
            o = self._submit(symbol, "sell", q)
        filled, px = float(o["filled_qty"]), float(o["filled_avg_price"])
        log(f"[{self.env.upper()}] Alpaca SELL {symbol}: filled {filled} @ {px}, order {o['id']}")
        # Sell fee is charged in USD and posted by Alpaca at end of day; the fee reconciler attaches it later.
        return {"qty": filled, "price": px, "fee": 0.0, "proceeds": filled * px, "order_id": o["id"],
                "fee_pending": True, "slippage": 1 - px / mid}


def alpaca_selftest(env: str = "paper", symbol: str = "BTC/USD", usd: float = 15.0) -> list[dict]:
    """End-to-end check of the real Alpaca order path on the PAPER account. Places one small buy and sells
    exactly what it bought. Not recorded as a bot trade, so it never pollutes what the bot learns."""
    steps = []

    def step(name, fn):
        t0 = time.time()
        try:
            detail = fn()
            steps.append({"step": name, "ok": True, "detail": detail, "ms": int((time.time() - t0) * 1000)})
            return True
        except Exception as e:
            steps.append({"step": name, "ok": False, "detail": str(e), "ms": int((time.time() - t0) * 1000)})
            return False

    if env != "paper":
        return [{"step": "safety", "ok": False, "detail": "The trade test only runs on the paper account"}]
    b = AlpacaBroker("paper")
    ctx = {}

    def s_account():
        a = b.check()
        if a["problems"]:
            raise RuntimeError("; ".join(a["problems"]))
        ctx["acct"] = a
        return (f"account {a['account']} ACTIVE, crypto {a['crypto_status']}, buying power ${a['buying_power']:,.2f}, "
                f"fee tier {a['crypto_tier'] or '—'}")

    def s_asset():
        a = b._asset(symbol)
        ctx["asset"] = a
        return (f"{a.get('symbol')} tradable · min order {a.get('min_order_size')} · "
                f"qty increment {a.get('min_trade_increment')}")

    def s_quote():
        bid, ask = get_price(symbol, "bid"), get_price(symbol, "ask")
        ctx["ask"] = ask
        return f"bid {bid:,.2f} / ask {ask:,.2f} (spread {(ask - bid) / ((ask + bid) / 2) * 100:.3f}%)"

    def s_buy():
        min_usd = float(ctx["asset"].get("min_order_size") or 0) * ctx["ask"] * 1.05
        ctx["before"] = b._held(symbol)[0]
        f = b.buy(symbol, max(usd, min_usd))
        ctx["buy"] = f
        return (f"filled {f['qty']:.8g} @ {f['price']:,.2f} (order {f['order_id']}) · slippage vs mid "
                f"{f['slippage'] * 100:+.3f}% · fee taken in coin ${f['fee']:.4f}")

    def s_position():
        held = b._held(symbol)[0]
        if held <= ctx["before"]:
            raise RuntimeError(f"position did not grow (before {ctx['before']}, now {held})")
        return f"Alpaca position now {held:.8g} (+{held - ctx['before']:.8g})"

    def s_sell():
        f = b.sell(symbol, ctx["buy"]["qty"])
        ctx["sell"] = f
        pnl = f["proceeds"] - ctx["buy"]["cost"]
        return (f"sold {f['qty']:.8g} @ {f['price']:,.2f} (order {f['order_id']}) · round trip ${pnl:+.4f} before "
                f"end-of-day sell fee")

    def s_history():
        ids = {ctx["buy"]["order_id"], ctx["sell"]["order_id"]}
        found = {o["id"] for o in b.recent_orders(50) or [] if o.get("id") in ids}
        if found != ids:
            raise RuntimeError(f"orders missing from Alpaca history: {ids - found}")
        return "both orders appear in Alpaca order history"

    for name, fn in [("Account", s_account), ("Asset rules", s_asset), ("Live quote", s_quote), ("Buy", s_buy),
                     ("Position updated", s_position), ("Sell", s_sell), ("Order history", s_history)]:
        if not step(name, fn):
            if "buy" in ctx and "sell" not in ctx and name != "Sell":
                step("Clean-up sell", lambda: s_sell())
            break
    log("Alpaca paper trade test: " + " | ".join(f"{x['step']} {'OK' if x['ok'] else 'FAILED: ' + x['detail']}"
                                                 for x in steps), "info" if all(x["ok"] for x in steps) else "warn")
    return steps


class SimBroker:
    """Offline simulator (DATA_SOURCE=synthetic only). Mimics the Alpaca broker's shape; never used with real data."""
    mode = env = "sim"
    START = 100000.0

    def cash(self) -> float:
        return float(get_setting("sim_cash", self.START))

    def _fee(self):
        return ALPACA_CRYPTO_FEES[1][1]

    def account(self):
        from .db import Position, session
        with session() as s:
            value = sum(p.qty * get_price(p.symbol) for p in s.query(Position).all())
        c = self.cash()
        return {"env": "sim", "account": "local simulator", "status": "ACTIVE", "crypto_status": "ACTIVE",
                "currency": "USD", "equity": c + value, "last_equity": float(get_setting("sim_last_equity", self.START)),
                "cash": c, "buying_power": c, "long_market_value": value, "crypto_tier": 1,
                "maker_fee": ALPACA_CRYPTO_FEES[1][0], "taker_fee": self._fee(),
                "trading_blocked": False, "account_blocked": False, "created_at": None}

    def check(self):
        return {**self.account(), "problems": []}

    def positions(self):
        from .db import Position, session
        out = {}
        with session() as s:
            for p in s.query(Position).all():
                px = get_price(p.symbol)
                out[p.symbol] = {"symbol": p.symbol, "qty": p.qty, "qty_available": p.qty, "avg_entry_price": p.entry_price,
                                 "current_price": px, "market_value": p.qty * px, "cost_basis": p.cost_usd,
                                 "unrealized_pl": p.qty * px - p.cost_usd,
                                 "unrealized_plpc": (p.qty * px - p.cost_usd) / p.cost_usd if p.cost_usd else 0}
        return out

    def equity_history(self, days):
        from sqlalchemy import select
        from .db import EquitySnapshot, now, session
        with session() as s:
            rows = s.execute(select(EquitySnapshot.ts, EquitySnapshot.equity)
                             .where(EquitySnapshot.ts >= now() - days * 86400).order_by(EquitySnapshot.ts)).all()
        return [{"ts": r[0], "equity": r[1]} for r in rows]

    def recent_orders(self, limit=100):
        return []

    def fee_activities(self, after=None):
        return []

    def sells_since(self, symbol, after):
        return None

    def tradable_symbols(self):
        from .market_data import _SYN_BASE
        return sorted(_SYN_BASE)

    def buy(self, symbol: str, usd: float) -> dict:
        st = get_settings()
        usd = min(usd, self.cash())
        if usd < 1:
            raise RuntimeError("Not enough simulated cash")
        px = get_price(symbol) * (1 + st["slippage"])
        qty = usd / px
        fee = qty * self._fee() * px
        set_setting("sim_cash", self.cash() - usd)
        return {"qty": qty * (1 - self._fee()), "price": px, "fee": fee, "cost": usd}

    def sell(self, symbol: str, qty: float) -> dict:
        st = get_settings()
        px = get_price(symbol) * (1 - st["slippage"])
        gross = qty * px
        fee = gross * self._fee()
        set_setting("sim_cash", self.cash() + gross - fee)
        return {"qty": qty, "price": px, "fee": fee, "proceeds": gross - fee}


def get_broker(mode: str):
    if config.DATA_SOURCE == "synthetic":
        if mode == "live":
            raise RuntimeError("Live trading is disabled in synthetic demo mode")
        return SimBroker()
    return AlpacaBroker(mode)
