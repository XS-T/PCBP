"""Strict fake Alpaca (paper + live + market data) for offline tests.

Behaves like Alpaca where the bot has been bitten before: rejects quantities in scientific notation or off the
asset's increment, an unencoded slash in /v2/assets/{symbol}, orders over $200k, selling more than held, and
1H portfolio history over 30+ days. Buy fees are taken in coin; sell fees post later as CFEE activities.
"""
import json, math, random, time, re
from datetime import datetime, timezone
import httpx

H = 3600
NOW = int(time.time()) // H * H
BASE = {"BTC/USD": 60000, "ETH/USD": 3000, "SOL/USD": 150, "AVAX/USD": 30, "DOGE/USD": 0.15, "LINK/USD": 15, "LTC/USD": 80}
TRADABLE = ["BTC/USD", "ETH/USD", "SOL/USD", "DOGE/USD", "LINK/USD", "LTC/USD", "BTC/USDT", "USDC/USD"]
FEE = 0.0025

def series(sym, days):
    rng = random.Random(sym); p = BASE[sym]; out = {}
    for t in range(NOW - days * 24 * H, NOW, H):
        p *= math.exp(rng.gauss(0, .009)); out[t] = p
    return out

def iso(t): return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def parse(s): return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())
def legacy(s): return s.replace("/", "")

class Alpaca:
    def __init__(self, days=300, cash=100000.0, tier=1):
        self.ser = {s: series(s, days) for s in BASE}
        self.st = {"pos": {}, "orders": [], "cash": {"paper": cash, "live": 500.0}, "tier": tier, "last_equity": None,
                   "cfee": [], "rejects": []}
        self.slip = 0.0003

    def px(self, s): return self.ser[s][NOW - H]
    def equity(self, env): return self.st["cash"][env] + sum(q * self.px(k[1]) for k, q in self.st["pos"].items() if k[0] == env)

    def __call__(self, req):
        env = "live" if req.headers["APCA-API-KEY-ID"].startswith("AK") else "paper"
        host, path, q = req.url.host, req.url.raw_path.decode().split("?")[0], req.url.params
        st = self.st
        if host == "data.alpaca.markets":
            if path.endswith("/bars"):
                syms = q["symbols"].split(","); a, b = parse(q["start"]), parse(q["end"]); tok = int(q.get("page_token") or 0)
                if q["timeframe"] == "1Min":  # minutes: a smooth path between the hourly prices (like Alpaca: only where it has data)
                    lo, hi = min(self.ser[syms[0]]), max(self.ser[syms[0]]) + H
                    rows = [(s, t) for s in syms for t in range(max(a, lo) // 60 * 60, min(b, hi - 60) + 1, 60) if t >= a]
                    def px_at(s, t):
                        h0 = t // H * H; p0 = self.ser[s].get(h0); p1 = self.ser[s].get(h0 + H, p0)
                        return p0 * (p1 / p0) ** ((t - h0) / H)
                else:
                    rows = [(s, t) for s in syms for t in sorted(self.ser[s]) if a <= t <= b]
                    def px_at(s, t): return self.ser[s][t]
                page = rows[tok:tok + int(q["limit"])]; bars = {}
                for s, t in page:
                    c = px_at(s, t); bars.setdefault(s, []).append({"t": iso(t), "o": c, "h": c * 1.003, "l": c * .997, "c": c, "v": random.random() * 10 + 1})
                nxt = tok + len(page); return httpx.Response(200, json={"bars": bars, "next_page_token": str(nxt) if nxt < len(rows) else None})
            if path.endswith("/latest/quotes"):
                return httpx.Response(200, json={"quotes": {s: {"bp": self.px(s) * .9995, "ap": self.px(s) * 1.0005} for s in q["symbols"].split(",")}})
        assert host == ("paper-api.alpaca.markets" if env == "paper" else "api.alpaca.markets"), host
        if path == "/v2/account":
            e = self.equity(env)
            return httpx.Response(200, json={"account_number": "PA" + env.upper(), "status": "ACTIVE", "crypto_status": "ACTIVE", "crypto_tier": st["tier"],
                "currency": "USD", "cash": str(st["cash"][env]), "non_marginable_buying_power": str(st["cash"][env]), "equity": str(e),
                "last_equity": str(st["last_equity"] or e), "long_market_value": str(e - st["cash"][env]), "trading_blocked": False, "account_blocked": False})
        if path == "/v2/assets":
            return httpx.Response(200, json=[{"symbol": s, "class": "crypto", "tradable": True, "status": "active",
                "min_order_size": "0.0001" if s.startswith("BTC") else "0.01", "min_trade_increment": "0.0001" if s.startswith("BTC") else "0.000001"} for s in TRADABLE])
        if path.startswith("/v2/assets/"):
            sym = path[len("/v2/assets/"):]
            if "/" in sym: return httpx.Response(404, json={"message": "route not found"})  # unencoded slash breaks routing
            return httpx.Response(404, json={"message": "asset not found"})
        if path == "/v2/positions":
            out = []
            for (e, s), v in st["pos"].items():
                if e != env: continue
                p = self.px(s); out.append({"symbol": legacy(s), "qty": str(v), "qty_available": str(v), "avg_entry_price": str(p * .99), "current_price": str(p),
                    "market_value": str(v * p), "cost_basis": str(v * p * .99), "unrealized_pl": str(v * p * .01), "unrealized_plpc": "0.0101", "asset_class": "crypto"})
            return httpx.Response(200, json=out)
        if path.startswith("/v2/positions/") and req.method == "DELETE":
            sym = next((k[1] for k in st["pos"] if k[0] == env and legacy(k[1]) == path.rsplit("/", 1)[1]), None)
            if not sym: return httpx.Response(404, json={"message": "position not found"})
            qty = st["pos"].pop((env, sym)); p = self.px(sym) * (1 - self.slip); st["cash"][env] += qty * p * (1 - FEE)
            st["cfee"].append({"id": f"cf{len(st['cfee'])}", "activity_type": "CFEE", "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                               "net_amount": str(-qty * p * FEE), "symbol": legacy(sym), "status": "executed"})
            o = {"id": f"o{len(st['orders'])}", "client_order_id": "close-pos", "symbol": sym, "side": "sell", "qty": repr(qty), "status": "filled",
                 "filled_qty": repr(qty), "filled_avg_price": str(p), "submitted_at": iso(int(time.time())), "filled_at": iso(int(time.time()))}
            st["orders"].append(o); return httpx.Response(200, json={**o, "status": "accepted", "filled_qty": "0"})
        if path == "/v2/orders" and req.method == "POST":
            b = json.loads(req.content); sym = b["symbol"]
            if "e" in b["qty"].lower() or not re.fullmatch(r"\d+(\.\d+)?", b["qty"]):
                st["rejects"].append(b["qty"]); return httpx.Response(422, json={"message": f"invalid qty {b['qty']}"})
            qty = float(b["qty"]); a = next(x for x in self(httpx.Request("GET", f"https://{host}/v2/assets", headers=req.headers)).json() if x["symbol"] == sym)
            if qty < float(a["min_order_size"]): return httpx.Response(422, json={"message": "qty below min_order_size"})
            from decimal import Decimal
            if (Decimal(b["qty"]) % Decimal(a["min_trade_increment"])) != 0:
                st["rejects"].append(b["qty"]); return httpx.Response(422, json={"message": f"qty {b['qty']} not a multiple of min_trade_increment"})
            if b["time_in_force"] not in ("gtc", "ioc"): return httpx.Response(422, json={"message": "bad tif"})
            p = self.px(sym) * (1 + self.slip if b["side"] == "buy" else 1 - self.slip)
            if qty * p > 200000: return httpx.Response(422, json={"message": "order notional exceeds 200k"})
            key = (env, sym)
            if b["side"] == "buy":
                if qty * p > st["cash"][env]: return httpx.Response(403, json={"message": "insufficient balance for USD"})
                st["cash"][env] -= qty * p; st["pos"][key] = st["pos"].get(key, 0) + qty * (1 - FEE)
            else:
                if qty > st["pos"].get(key, 0) + 1e-12: return httpx.Response(403, json={"message": "insufficient qty"})
                st["pos"][key] -= qty; st["cash"][env] += qty * p * (1 - FEE)
                st["cfee"].append({"id": f"cf{len(st['cfee'])}", "activity_type": "CFEE", "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                                   "net_amount": str(-qty * p * FEE), "symbol": legacy(sym), "status": "executed"})
                if st["pos"][key] < 1e-12: del st["pos"][key]
            o = {"id": f"o{len(st['orders'])}", "client_order_id": b["client_order_id"], "symbol": sym, "side": b["side"], "qty": b["qty"],
                 "status": "filled", "filled_qty": b["qty"], "filled_avg_price": str(p), "submitted_at": iso(int(time.time())), "filled_at": iso(int(time.time()))}
            st["orders"].append(o); return httpx.Response(200, json={**o, "status": "pending_new", "filled_qty": "0", "filled_avg_price": None})
        if path == "/v2/orders" and req.method == "GET":
            rows = list(reversed(st["orders"]))
            if q.get("status") == "closed": rows = [o for o in rows if o["status"] in ("filled", "canceled")]
            return httpx.Response(200, json=rows[:int(q.get("limit", 50))])
        if path.startswith("/v2/orders/"):
            return httpx.Response(200, json=next(o for o in st["orders"] if o["id"] == path.rsplit("/", 1)[1]))
        if path == "/v2/account/activities/CFEE":
            return httpx.Response(200, json=list(reversed(st["cfee"])))
        if path == "/v2/account/portfolio/history":
            if q["timeframe"] != "1D":
                n, unit = int(q["period"][:-1]), q["period"][-1]
                if unit != "D" or n >= 30: return httpx.Response(422, json={"message": "intraday timeframe requires period < 30 days"})
            return httpx.Response(200, json={"timestamp": [NOW - 7200, NOW - 3600, NOW], "equity": [100000, 99000, self.equity(env)],
                "profit_loss": [0, 0, 0], "profit_loss_pct": [0, 0, 0], "base_value": 100000, "timeframe": q["timeframe"]})
        return httpx.Response(404, json={"message": "unmocked " + req.method + " " + path})

def install(mock):
    import app.alpaca_client as ac
    orig = ac.AlpacaClient.__init__
    def patched(self, key, secret, env="paper", timeout=20):
        orig(self, key, secret, env, timeout)
        self.http = httpx.Client(headers=self.http.headers, transport=httpx.MockTransport(mock))
    ac.AlpacaClient.__init__ = patched
    import app.brokers as br; br.time.sleep = lambda s: None
