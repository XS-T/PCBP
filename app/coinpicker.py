"""Coin picker: rank every coin Alpaca lists as tradable by what the data says about trading it.

For each USD pair (stablecoins skipped) the scan uses about a year of Alpaca hourly candles:
  history      — how many days of candles exist (needs ~300+ to learn from)
  spread       — live bid/ask spread from Alpaca's quote (a hidden cost on every trade)
  activity     — median USD traded per day on Alpaca
  cost share   — round-trip fees + spread as a share of a typical move over your horizon
  random entry — how buying at a random time would have done under the realistic grading
  model skill  — the current model's own picks on that coin, graded as real trades, on data it never trained on:
                 coins it trained on use that training's held-out exam; coins it never saw are scored on their
                 last 180 days (the model has never seen that coin at all)
A coin is RECOMMENDED when it has enough history, a reasonable spread, enough signals to judge, and the model's
picks on it made money after all costs. Ranking: model edge first (avg net x sqrt(signals)), then skill (AUC).
"""
import threading
import time

import numpy as np
from sqlalchemy import select

from .db import CoinScan, ModelVersion, get_settings, log, now, session, set_setting
from . import mtf
from .models import model_X
from .features import FEATURES, add_realistic_labels, build_features
from .market_data import BENCH, get_prices, load_candles, sync_candles

STABLE = {"USDT", "USDC", "DAI", "PYUSD", "USDG", "TUSD", "BUSD", "GUSD", "FDUSD"}
MAX_SPREAD = 0.005      # half-spread above 0.5% per side = too expensive to trade
MIN_DAYS = 300
MIN_SIGNALS = 10

state = {"running": False, "done": 0, "total": 0, "symbol": None, "started": None, "finished": None, "error": None}


def _champion_per_symbol(brain):
    with session() as s:
        mv = s.get(ModelVersion, brain.version) if brain.version else None
        return dict((mv.metrics or {}).get("per_symbol") or {}) if mv else {}


def score_coin(sym, st, brain, per_symbol, btc4):
    from .learner import coin_score
    tfh = 4 if st["timeframe"] == "4h" else 1
    tfs = tfh * 3600
    hourly = load_candles(sym, "1h")
    out = {"symbol": sym, "in_use": sym in st["symbols"]}
    if hourly.empty:
        out.update(eligible=False, reason="no candle data from Alpaca")
        return out
    days = (int(hourly["ts"].iloc[-1]) - int(hourly["ts"].iloc[0])) / 86400
    out["history_days"] = round(days)
    last = hourly[hourly["ts"] >= hourly["ts"].iloc[-1] - 365 * 86400]
    day = (last["ts"] // 86400)
    out["usd_per_day"] = float((last["volume"] * last["close"]).groupby(day).sum().median())
    try:
        bid, ask = get_prices([sym], "bid").get(sym), get_prices([sym], "ask").get(sym)
        out["half_spread"] = (ask - bid) / (ask + bid) if bid and ask else None
    except Exception:
        out["half_spread"] = None
    hs = max(out["half_spread"] or 0.0, st["slippage"])
    rt = 2 * (st["fee_rate"] + hs)
    H = st["horizon_hours"]
    c = last["close"].to_numpy(float)
    moves = np.abs(c[H:] / c[:-H] - 1) if len(c) > H else np.array([])
    out["median_move"] = float(np.median(moves)) if len(moves) else None
    out["cost_share"] = rt / out["median_move"] if out["median_move"] else None
    df4 = load_candles(sym, st["timeframe"])
    if len(df4) < 300:
        out.update(eligible=False, reason=f"only {round(days)} days of history (needs {MIN_DAYS})")
        return out
    sim_st = {**st, "slippage": hs}
    f = build_features(df4, None if sym == BENCH else btc4)
    f = mtf.attach(f, sym, tfs)
    f = add_realistic_labels(f, hourly, tfs, sim_st)
    recent = f[f["ts"] >= f["ts"].max() - 180 * 86400].dropna(subset=["y"] + FEATURES[:20])
    out["random_win_rate"] = float((recent["fwd_ret"] > 0).mean()) if len(recent) else None
    out["random_avg_net"] = float(recent["fwd_ret"].mean()) if len(recent) else None
    in_sample = False
    if sym in per_symbol:
        skill, out["skill_source"] = per_symbol[sym], "held-out exam from training"
    elif sym in st["symbols"] and brain.model is not None and len(recent) >= 50:
        # the model trained on this coin's recent data, so scoring it there would flatter it
        p = brain.model.predict_proba(model_X(brain.model, recent, FEATURES))[:, 1]
        skill = coin_score(p, recent["y"].to_numpy(), recent["fwd_ret"].to_numpy(), st["entry_threshold"])
        out["skill_source"] = "model trained on these days — not a fair test, retrain for one"
        in_sample = True
    elif brain.model is not None and len(recent) >= 50:
        p = brain.model.predict_proba(model_X(brain.model, recent, FEATURES))[:, 1]
        skill = coin_score(p, recent["y"].to_numpy(), recent["fwd_ret"].to_numpy(), st["entry_threshold"])
        out["skill_source"] = "last 180 days, coin never seen by the model"
    else:
        skill, out["skill_source"] = {}, None
    out.update({k: skill.get(k) for k in ("auc", "signals", "signal_avg_net", "signal_win_rate")})
    reasons = []
    if days < MIN_DAYS:
        reasons.append(f"only {round(days)} days of history")
    if out["half_spread"] is not None and out["half_spread"] > MAX_SPREAD:
        reasons.append(f"spread too wide ({out['half_spread'] * 200:.2f}% round trip)")
    if not skill:
        reasons.append("no model yet")
    elif in_sample:
        reasons.append("no fair exam yet — retrain, then scan again")
    elif (out["signals"] or 0) < MIN_SIGNALS:
        reasons.append(f"too few signals to judge ({out['signals'] or 0})")
    elif (out["signal_avg_net"] or 0) <= 0:
        reasons.append(f"model's picks lost money after costs ({(out['signal_avg_net'] or 0) * 100:+.2f}% avg)")
    out["eligible"] = not reasons
    out["reason"] = "; ".join(reasons) or "model's picks made money after costs"
    out["score"] = ((out["signal_avg_net"] or 0) * np.sqrt(out["signals"] or 0) + 0.05 * ((out["auc"] or 0.5) - 0.5)
                    if skill else -1.0)
    return out


def run_scan(brain, broker, download_days=400):
    if state["running"]:
        return
    state.update(running=True, done=0, total=0, symbol=None, started=now(), finished=None, error=None)
    try:
        st = get_settings()
        cands = [s for s in broker.tradable_symbols() if s.endswith("/USD") and s.split("/")[0] not in STABLE]
        state["total"] = len(cands)
        sync_candles(BENCH, 0)
        btc4 = load_candles(BENCH, st["timeframe"])
        per_symbol = _champion_per_symbol(brain)
        results = []
        for i, sym in enumerate(cands):
            state.update(done=i, symbol=sym)
            try:
                if sym not in st["symbols"]:
                    sync_candles(sym, download_days)  # a year+ is enough to judge; picked coins get full history
                results.append(score_coin(sym, st, brain, per_symbol, btc4))
            except Exception as e:
                results.append({"symbol": sym, "eligible": False, "reason": f"scan failed: {e}"})
            time.sleep(0.05)
        ranked = sorted(results, key=lambda r: (r.get("eligible", False), r.get("score", -1)), reverse=True)
        for rank, r in enumerate(ranked, 1):
            r["rank"] = rank
        with session() as s:
            s.query(CoinScan).delete()
            for r in ranked:
                s.add(CoinScan(symbol=r["symbol"], data=r))
        set_setting("last_coin_scan", now())
        n_ok = sum(1 for r in ranked if r.get("eligible"))
        log(f"Coin scan finished: {len(ranked)} Alpaca coins checked, {n_ok} recommended "
            f"({', '.join(r['symbol'] for r in ranked if r.get('eligible'))[:300] or 'none'})")
    except Exception as e:
        state["error"] = str(e)
        log(f"Coin scan failed: {e!r}", "error")
    finally:
        state.update(running=False, done=state["total"], symbol=None, finished=now())


def results():
    with session() as s:
        rows = s.scalars(select(CoinScan)).all()
    return sorted([r.data for r in rows], key=lambda d: d.get("rank", 999))


def recommended(n: int) -> list[str]:
    return [r["symbol"] for r in results() if r.get("eligible")][:n]


def start_scan(brain, broker, then_apply: int | None = None):
    def job():
        run_scan(brain, broker)
        if then_apply:
            picks = recommended(then_apply)
            if len(picks) >= 2 and set(picks) != set(get_settings()["symbols"]):
                set_setting("symbols", picks)
                log(f"Auto coin pick: now trading {', '.join(picks)} — retraining", "warn")
                if not brain.training:
                    brain.train(reason="coin list re-picked from data")
            elif len(picks) < 2:
                log("Auto coin pick: fewer than 2 coins qualified — keeping the current list", "warn")
    threading.Thread(target=job, daemon=True, name="coin-scan").start()
