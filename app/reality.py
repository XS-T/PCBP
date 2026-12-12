"""Reality checks: hallucination control for a trading model.

The bot has no language model, so "hallucination" here means acting confidently on something that isn't backed by
real data: a stale or broken candle, a bad quote, a market unlike anything the model was trained on, two models that
disagree, or a model whose stated confidence keeps turning out wrong. Each check below catches one of those. When a
check fails the bot ABSTAINS (records the prediction with the reason, grades it later, never trades on it) and logs a
CheckEvent you can see on the Checks tab.

Correction:
  automatic — the overconfidence monitor refits calibration, raises the entry threshold, retrains, and (live) pauses
              entries until a retrained model has proven itself.
  by you    — flag a prediction or a trade so it's never learned from, mark a bad candle range (excluded from training
              and grading, and re-fetched from Alpaca), pause a coin.
"""
import math
import time

import numpy as np
from sqlalchemy import select

from .db import BadRange, CheckEvent, Prediction, get_setting, log, now, session, set_setting
from .features import FEATURES

_recent_events: dict[tuple, float] = {}


def event(kind: str, detail: str, symbol: str | None = None, action: str = "abstained", quiet_secs=3600):
    """Record a check that fired. The same (symbol, kind, action) is recorded at most once an hour, so a problem
    that lasts doesn't flood the log."""
    key = (symbol, kind, action)
    if time.time() - _recent_events.get(key, 0) < quiet_secs:
        return
    _recent_events[key] = time.time()
    with session() as s:
        s.add(CheckEvent(symbol=symbol, kind=kind, detail=detail[:1000], action=action))
    log(f"Reality check [{kind}]{' ' + symbol if symbol else ''}: {detail} -> {action}", "warn")


# ---------------------------------------------------------------- data integrity
def check_data(symbol: str, hourly, st: dict, live_px: float | None = None) -> list[str]:
    """Problems with the candle data a prediction would be built on. Empty list = data looks real and current."""
    problems = []
    if hourly is None or len(hourly) < 60:
        return ["not enough candle history"]
    last_open = int(hourly["ts"].iloc[-1])
    age_h = (now() - (last_open + 3600)) / 3600
    if age_h > st["max_data_age_hours"]:
        problems.append(f"stale data: newest Alpaca candle closed {age_h:.1f}h ago")
    recent = hourly[hourly["ts"] >= last_open - 48 * 3600]
    missing = 48 - (len(recent) - 1)
    if missing > st["max_gap_hours"]:
        problems.append(f"gaps: {missing} of the last 48 hourly candles are missing")
    c = hourly["close"].to_numpy(float)
    r = np.diff(np.log(c[-200:]))
    if len(r) > 30:
        typical = float(np.median(np.abs(r[:-1]))) or 1e-9
        last_move = abs(float(r[-1]))
        if last_move > st["bad_tick_sigma"] * typical * 1.4826:  # MAD -> sigma
            problems.append(f"suspect candle: last move {last_move * 100:.1f}% vs typical {typical * 100:.2f}%")
        hi, lo = hourly["high"].iloc[-1], hourly["low"].iloc[-1]
        if hi < lo or lo <= 0 or not (lo <= c[-1] <= hi):
            problems.append("broken candle: close outside its own high/low")
    if live_px:
        dev = abs(live_px / c[-1] - 1)
        if dev > st["max_quote_deviation"] * max(1.0, age_h):
            problems.append(f"quote mismatch: live Alpaca quote {live_px:.6g} is {dev * 100:.1f}% from the last candle")
    return problems


def quote_is_sane(symbol: str, px: float, hourly, limit=0.15) -> bool:
    """A live quote wildly off the recent candles is treated as a bad tick (never triggers a stop by itself)."""
    if hourly is None or hourly.empty or not px:
        return True
    ref = float(hourly["close"].iloc[-1])
    return abs(px / ref - 1) <= limit


# ---------------------------------------------------------------- out of distribution
def feature_ranges(df) -> dict:
    """What 'normal' looked like in the training data, per feature (stored with each model)."""
    out = {}
    for k in FEATURES:
        v = df[k].to_numpy(float)
        v = v[np.isfinite(v)]
        if len(v) < 100:
            continue
        lo, hi = np.quantile(v, [0.001, 0.999])
        out[k] = [float(lo), float(hi), float(v.mean()), float(v.std() or 1.0)]
    return out


def check_ood(feats: dict, ranges: dict, max_features: int) -> tuple[list[str], list[str]]:
    """Features far outside anything the model has seen. Returns (problems, out_of_range_feature_names)."""
    if not ranges:
        return [], []
    out = []
    for k, (lo, hi, mu, sd) in ranges.items():
        v = feats.get(k)
        if v is None or not math.isfinite(v):
            continue
        span = (hi - lo) or sd
        if v < lo - 0.25 * span or v > hi + 0.25 * span or abs(v - mu) > 8 * sd:
            out.append(k)
    if len(out) >= max_features:
        return [f"out of range: {len(out)} market features outside anything seen in training ({', '.join(out[:5])})"], out
    return [], out


def check_disagreement(components: dict | None, limit: float) -> list[str]:
    if not components or "neural" not in components or "gbm" not in components:
        return []
    d = abs(components["neural"] - components["gbm"])
    if d > limit:
        return [f"models disagree: neural network {components['neural']:.2f} vs trees {components['gbm']:.2f}"]
    return []


# ---------------------------------------------------------------- bad data ranges (your corrections)
def bad_ranges(symbol: str | None = None) -> list[BadRange]:
    with session() as s:
        q = select(BadRange)
        if symbol:
            q = q.where(BadRange.symbol == symbol)
        return s.scalars(q).all()


def in_bad_range(ranges: list, start: int, end: int) -> bool:
    return any(r.start <= end and r.end >= start for r in ranges)


def exclude_predictions_in_ranges():
    """Predictions whose decision or grading path touches a bad range are excluded from learning."""
    n = 0
    with session() as s:
        for r in s.scalars(select(BadRange)).all():
            for p in s.scalars(select(Prediction).where(Prediction.symbol == r.symbol, Prediction.excluded.is_not(True),
                                                        Prediction.ts <= r.end, Prediction.resolve_ts >= r.start)):
                p.excluded, p.note, n = True, f"bad data range #{r.id}", n + 1
    return n


# ---------------------------------------------------------------- overconfidence / drift monitor
def confidence_report(window=60) -> dict:
    """Recent signals: what the bot said vs what happened. The core 'is it hallucinating?' number."""
    thr = get_setting("entry_threshold")
    with session() as s:
        rows = s.execute(select(Prediction.prob, Prediction.outcome, Prediction.abstain_reason)
                         .where(Prediction.resolved.is_(True), Prediction.outcome.is_not(None),
                                Prediction.net_return.is_not(None), Prediction.excluded.is_not(True),
                                Prediction.prob >= thr)
                         .order_by(Prediction.id.desc()).limit(window)).all()
    rows = [r for r in rows if not r[2]]
    if not rows:
        return {"n": 0}
    p = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    stated, actual = float(p.mean()), float(y.mean())
    se = math.sqrt(max(stated * (1 - stated), 1e-6) / len(y))
    z = (actual - stated) / se
    return {"n": int(len(y)), "stated": stated, "actual": actual, "gap": actual - stated, "z": float(z),
            "overconfident": bool(len(y) >= 30 and z < -2.0 and actual < stated - 0.10)}


def ood_rate(hours=48) -> float | None:
    with session() as s:
        rows = s.execute(select(Prediction.abstain_reason).where(Prediction.created_at >= now() - hours * 3600)).all()
    if not rows:
        return None
    return sum(1 for r in rows if r[0] and "out of range" in r[0]) / len(rows)


def monitor(brain, st) -> dict:
    """Runs after each grading pass. If stated confidence keeps beating reality, correct it."""
    rep = confidence_report()
    rep["ood_rate_48h"] = ood_rate()
    rep["guard_pause"] = bool(get_setting("guard_pause", False))
    if rep.get("overconfident"):
        detail = (f"last {rep['n']} signals said {rep['stated'] * 100:.0f}% on average but only "
                  f"{rep['actual'] * 100:.0f}% made money (z={rep['z']:.1f})")
        brain.refit_calibrator(min_n=30)
        new_thr = min(0.85, round(st["entry_threshold"] + 0.02, 3))
        if new_thr > st["entry_threshold"]:
            set_setting("entry_threshold", new_thr)
        retrain = not brain.training and now() - brain.last_train_ts > 6 * 3600
        event("overconfident", detail, action=f"recalibrated, threshold -> {new_thr:.2f}"
              + (", retraining" if retrain else " (model retrained recently; next scheduled retrain will include this)"))
        if retrain:
            import threading
            threading.Thread(target=brain.train, kwargs={"reason": "overconfidence detected"}, daemon=True).start()
        if st.get("overconfidence_pause_live") and not get_setting("guard_pause", False):
            set_setting("guard_pause", True)
            set_setting("guard_pause_since", now())
            event("overconfident", "live entries paused until a retrained model passes the edge check",
                  action="paused live entries")
        rep["guard_pause"] = True
    elif get_setting("guard_pause", False) and brain.edge_ok and brain.last_train_ts > (get_setting("guard_pause_since") or 0):
        set_setting("guard_pause", False)
        event("recovered", "a model retrained after the pause passed the edge check", action="live entries resumed")
        rep["guard_pause"] = False
    rep["ood_alert"] = bool(rep["ood_rate_48h"] is not None and rep["ood_rate_48h"] > 0.3)
    if rep["ood_alert"] and not brain.training and now() - brain.last_train_ts > 6 * 3600:
        event("drift", f"{rep['ood_rate_48h'] * 100:.0f}% of predictions in 48h were outside the training range",
              action="retraining on the newest data")
        import threading
        threading.Thread(target=brain.train, kwargs={"reason": "market drifted out of range"}, daemon=True).start()
    return rep
