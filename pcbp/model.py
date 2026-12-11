"""Online self-learning model.

A ridge-regularised linear model trained by SGD, one observation at a
time. It NEVER stops learning: every completed prediction is fed back
as a training example the moment the actual outcome is known.

Includes:
- running feature standardisation (online mean/var, unbiased)
- adaptive learning-rate decay
- rolling directional-accuracy tracking
- simple online hyperparameter self-tuning: when rolling accuracy is
  poor, the model automatically widens its regularisation and slows
  its learning rate (stability over noise); when accuracy is good it
  decays learning rate gracefully to consolidate.

No AI/LLM required — learning works fully offline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
import math
import time

import numpy as np

from .features import FEATURE_DIM


@dataclass
class ModelStats:
    n_updates: int = 0
    n_predictions: int = 0
    directional_hits: int = 0
    directional_misses: int = 0
    mae_sum: float = 0.0
    mse_sum: float = 0.0
    rolling_window: int = 200
    # true bounded window of recent outcomes (1=hit, 0=miss); this is the
    # ONLY source of rolling accuracy — see model VERSION 3 notes below
    recent_outcomes: deque = field(default_factory=deque)
    accuracy_history: list[float] = field(default_factory=list)
    # lessons from the bot's own closed trades (see OnlineModel.learn_from_trade)
    trade_lessons: int = 0
    trade_wins: int = 0
    trade_net_sum: float = 0.0

    @property
    def recent_correct(self) -> int:
        return int(sum(self.recent_outcomes))

    @property
    def recent_total(self) -> int:
        return len(self.recent_outcomes)

    @property
    def directional_accuracy(self) -> float:
        tot = self.directional_hits + self.directional_misses
        return self.directional_hits / tot if tot else 0.0

    @property
    def rolling_accuracy(self) -> float:
        return self.recent_correct / self.recent_total if self.recent_total else 0.0

    @property
    def mae(self) -> float:
        n = self.directional_hits + self.directional_misses
        return self.mae_sum / n if n else 0.0


class OnlineModel:
    """Ridge-linear online learner with SGD and adaptive regularisation.

    VERSION 3: rolling accuracy now comes from a true bounded window of
    recent outcomes. v2's proportional-decay counters could never drop
    below ~50% (round(c*200/201) == c for c<=100), so the ``acc < 0.45``
    self-tune branch was dead code and the model kept chasing a hostile
    regime after a shift instead of backing off.
    """

    VERSION = 3

    def __init__(
        self,
        n_features: int = FEATURE_DIM,
        learning_rate: float = 0.02,
        lr_decay: float = 0.9995,
        l2_reg: float = 1e-4,
        seed: int = 7,
        lr_floor: float = 0.002,
    ) -> None:
        self.n_features = n_features
        # inputs the linear path learns from: all of them, except inputs added later (the multi-timeframe view),
        # which only the neural network uses — on the plain SGD path they added noise and cost accuracy
        self.n_linear = n_features
        self.rng = np.random.default_rng(seed)
        self.w = np.zeros(n_features, dtype=float)
        self.b = 0.0
        self.base_lr = learning_rate
        self.lr_decay = lr_decay
        self.lr = learning_rate
        self.lr_floor = lr_floor
        self.l2_reg = l2_reg
        # online standardisation state
        self.f_mean = np.zeros(n_features, dtype=float)
        self.f_m2 = np.zeros(n_features, dtype=float)
        # per-feature sample counts (equal for every feature unless inputs were added later: expand_features)
        self.f_count = np.full(n_features, 1e-4)
        self.stats = ModelStats()
        self.tuned_at = 0
        self._tune_counter = 0

    # ------------------------------------------------------------------
    def _standardise(self, x: np.ndarray, update: bool) -> np.ndarray:
        if update:
            self.f_count += 1.0
            delta = x - self.f_mean
            self.f_mean += delta / self.f_count
            self.f_m2 += delta * (x - self.f_mean)
        var = self.f_m2 / np.maximum(self.f_count - 1.0, 1.0)
        z = (x - self.f_mean) / np.sqrt(var + 1e-8)
        # hard bound keeps any early-sample degenerate scaling from exploding
        return np.clip(z, -10.0, 10.0)

    # ------------------------------------------------------------------
    def predict(self, x: np.ndarray) -> float:
        """Predict next-horizon log-return (does not train)."""
        z = self._standardise(np.asarray(x, dtype=float), update=False)
        self.stats.n_predictions += 1
        return self.predict_scaled(z)

    def predict_scaled(self, z: np.ndarray) -> float:
        return float(np.dot(self.w, z) + self.b)

    # ------------------------------------------------------------------
    def update(self, x: np.ndarray, actual: float) -> dict | None:
        """SGD update from a realised outcome. Returns step diagnostics.

        F2 fix: returns None (and skips the update entirely) when either
        the features or the outcome is non-finite — one poisoned tick
        must not corrupt the weights, which persist across restarts.
        """
        if not np.isfinite(actual):
            return None
        xv = np.asarray(x, dtype=float)
        if xv.shape != (self.n_features,) or not np.all(np.isfinite(xv)):
            return None
        z = self._standardise(xv, update=True)
        pred = self.predict_scaled(z)
        err = float(np.clip(actual - pred, -5.0, 5.0))

        self._apply_gradient(z, err)

        self.lr = max(self.lr * self.lr_decay, self.lr_floor)
        self.stats.n_updates += 1

        # outcome bookkeeping (direction = sign agreement with nonzero pred)
        hit = (pred > 0) == (actual > 0)
        if hit:
            self.stats.directional_hits += 1
        else:
            self.stats.directional_misses += 1
        # true bounded rolling window: append newest, drop oldest past cap.
        # (v2 used a proportional-decay shortcut that could never fall below
        # ~50%, which blinded the self-tuner to hostile regimes.)
        self.stats.recent_outcomes.append(1 if hit else 0)
        while len(self.stats.recent_outcomes) > self.stats.rolling_window:
            self.stats.recent_outcomes.popleft()
        self.stats.mae_sum += abs(err)
        self.stats.mse_sum += err * err

        self._tune_counter += 1
        if self._tune_counter >= 50:
            self._tune_counter = 0
            self._self_tune()

        return {"err": float(err), "pred": pred, "hit": bool(hit)}

    def learn_from_trade(self, x: np.ndarray, realized: float, weight: float = 3.0) -> dict | None:
        """A closed trade as a lesson: the features the bot saw when it bought, and what the round trip really
        earned after fees (log return). Weighted (default 3x a normal outcome) because it is a real result, not a
        hypothetical. It does not touch the prediction track record (accuracy, self-tuning) or the normaliser."""
        xv = np.asarray(x, dtype=float)
        if xv.shape != (self.n_features,) or not np.all(np.isfinite(xv)) or not math.isfinite(realized):
            return None
        w = min(max(float(weight), 0.0), 10.0)
        if w == 0.0:
            return None
        z = self._standardise(xv, update=False)
        pred = self.predict_scaled(z)
        err = float(np.clip(realized - pred, -5.0, 5.0))
        self._apply_gradient(z, float(np.clip(err * w, -5.0, 5.0)))
        s = self.stats
        s.trade_lessons += 1
        s.trade_wins += int(realized > 0)
        s.trade_net_sum += float(realized)
        return {"predicted": pred, "realized": realized, "weight": w}

    def _apply_gradient(self, z: np.ndarray, err: float) -> None:
        """One SGD step. The neural model (pcbp.neural) overrides this to train its network too."""
        # gradient of 0.5*(err^2) + 0.5*l2*||w||^2
        self._linear_step(z, err)
        self.b += self.lr * err
        # safety: bound the weight vector (guards against pathological runs)
        w_norm = float(np.linalg.norm(self.w))
        if w_norm > 50.0:
            self.w *= 50.0 / w_norm

    def _linear_step(self, z: np.ndarray, err: float) -> None:
        if self.n_linear >= self.n_features:
            self.w += self.lr * (err * z - self.l2_reg * self.w)
        else:
            k = self.n_linear
            self.w[:k] += self.lr * (err * z[:k] - self.l2_reg * self.w[:k])

    def _shrink(self, factor: float) -> None:
        self.w *= factor

    def expand_features(self, n: int) -> int:
        """Add inputs (e.g. the multi-timeframe view) without losing anything learned: the new inputs start with
        zero weight, so predictions are unchanged until they prove useful, and get their own normaliser counts."""
        k = int(n) - self.n_features
        if k <= 0:
            return 0
        self.w = np.r_[self.w, np.zeros(k)]
        self.f_mean = np.r_[self.f_mean, np.zeros(k)]
        self.f_m2 = np.r_[self.f_m2, np.zeros(k)]
        self.f_count = np.r_[self.f_count, np.full(k, 1e-4)]
        self.n_features = int(n)
        return k

    # ------------------------------------------------------------------
    def _self_tune(self) -> None:
        """Online hyperparameter self-tuning (no AI needed).

        Every 50 updates, judged on the true bounded rolling window:
        - acc < 0.45: the environment is ANTI-correlated with what we
          learned (a plain noise floor for a linear model is ~50%; a
          sustained 200-outcome window well below that means the world
          flipped). Raise regularisation AND re-energise the learning
          rate so the model can unlearn fast, and shrink current weights.
        - 0.45 <= acc < 0.50: noise-dominated; back off gently.
        - acc > 0.60: learning is working; relax regularisation and let
          the normal decay consolidate.
        """
        acc = self.stats.rolling_accuracy
        if self.stats.recent_total < 25:
            return
        if acc < 0.45:
            self.l2_reg = min(self.l2_reg * 1.5, 1e-1)
            self._shrink(0.98)
            # re-energise: adaptation requires headroom, not a frozen lr
            self.lr = min(max(self.lr * 1.5, self.lr_floor), self.base_lr)
        elif acc < 0.50:
            self.l2_reg = min(self.l2_reg * 1.2, 1e-1)
            self.lr = max(self.lr * 0.95, self.lr_floor)
        elif acc > 0.60:
            self.l2_reg = max(self.l2_reg * 0.9, 1e-6)
        self.stats.accuracy_history.append(round(acc, 4))

    # ------------------------------------------------------------------
    def accuracy_report(self, target: float = 0.95) -> dict:
        s = self.stats
        n = s.directional_hits + s.directional_misses
        return {
            "n_outcomes": n,
            "directional_accuracy": round(s.directional_accuracy, 4),
            "rolling_accuracy": round(s.rolling_accuracy, 4),
            "mae": round(s.mae, 6),
            "rmse": round((s.mse_sum / n) ** 0.5, 6) if n else 0.0,
            "n_updates": s.n_updates,
            "learning_rate": round(self.lr, 6),
            "l2_reg": round(self.l2_reg, 8),
            "target": target,
            "meets_target": s.directional_accuracy >= target,
        }

    # ------------------------------------------------------------------
    # persistence — the bot's long-term memory
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        s = self.stats
        return {
            "version": self.VERSION,
            "kind": "linear",
            "saved_at": time.time(),
            "n_features": self.n_features,
            "n_linear": self.n_linear,
            "w": self.w.tolist(),
            "b": self.b,
            "lr": self.lr,
            "base_lr": self.base_lr,
            "lr_decay": self.lr_decay,
            "lr_floor": self.lr_floor,
            "l2_reg": self.l2_reg,
            "f_mean": self.f_mean.tolist(),
            "f_m2": self.f_m2.tolist(),
            # one number while every input has the same count (the original format), else one per input
            "f_count": float(self.f_count[0]) if np.all(self.f_count == self.f_count[0]) else self.f_count.tolist(),
            "stats": {
                "n_updates": s.n_updates,
                "trade_lessons": s.trade_lessons,
                "trade_wins": s.trade_wins,
                "trade_net_sum": s.trade_net_sum,
                "n_predictions": s.n_predictions,
                "directional_hits": s.directional_hits,
                "directional_misses": s.directional_misses,
                "mae_sum": s.mae_sum,
                "mse_sum": s.mse_sum,
                "rolling_window": s.rolling_window,
                "recent_outcomes": list(s.recent_outcomes),
                "accuracy_history": s.accuracy_history[-200:],
            },
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OnlineModel":
        m = cls(
            n_features=int(d["n_features"]),
            learning_rate=float(d.get("base_lr", 0.02)),
            lr_decay=float(d.get("lr_decay", 0.9995)),
            l2_reg=float(d.get("l2_reg", 1e-4)),
            lr_floor=float(d.get("lr_floor", 0.002)),
        )
        w = np.array(d["w"], dtype=float)
        f_mean = np.array(d["f_mean"], dtype=float)
        f_m2 = np.array(d["f_m2"], dtype=float)
        # F2 fix: a NaN checkpoint (NaN is valid JSON) must not load and
        # silently poison every future prediction — reject it so the
        # engine starts from a fresh model instead.
        if (
            w.shape != (m.n_features,)
            or f_mean.shape != (m.n_features,)
            or f_m2.shape != (m.n_features,)
            or not np.all(np.isfinite(w))
            or not np.all(np.isfinite(f_mean))
            or not np.all(np.isfinite(f_m2))
            or not math.isfinite(float(d["b"]))
            or not math.isfinite(m.base_lr)
        ):
            raise ValueError("checkpoint contains non-finite/wrong-shape values")
        m.w = w
        m.n_linear = min(max(int(d.get("n_linear", m.n_features)), 1), m.n_features)
        if m.n_linear < m.n_features:
            m.w[m.n_linear:] = 0.0
        m.b = float(d["b"])
        m.lr = float(d.get("lr", m.base_lr))
        if not math.isfinite(m.lr):
            m.lr = m.base_lr
        m.f_mean = f_mean
        m.f_m2 = f_m2
        fc = d.get("f_count", 1.0)
        try:
            fc = np.broadcast_to(np.asarray(fc, dtype=float), (m.n_features,)).copy()
        except (TypeError, ValueError):
            fc = np.ones(m.n_features)
        m.f_count = np.where(np.isfinite(fc) & (fc > 0.0), fc, 1.0)
        st = d.get("stats", {})
        s = m.stats
        s.n_updates = int(st.get("n_updates", 0))
        s.n_predictions = int(st.get("n_predictions", 0))
        s.directional_hits = int(st.get("directional_hits", 0))
        s.directional_misses = int(st.get("directional_misses", 0))
        s.mae_sum = float(st.get("mae_sum", 0.0))
        s.mse_sum = float(st.get("mse_sum", 0.0))
        s.rolling_window = int(st.get("rolling_window", 200))
        s.accuracy_history = list(st.get("accuracy_history", []))
        s.trade_lessons = int(st.get("trade_lessons", 0))
        s.trade_wins = int(st.get("trade_wins", 0))
        s.trade_net_sum = float(st.get("trade_net_sum", 0.0))
        if not math.isfinite(s.trade_net_sum):
            s.trade_net_sum = 0.0
        if "recent_outcomes" in st:
            s.recent_outcomes = deque(
                (int(v) for v in st["recent_outcomes"] if v in (0, 1)),
                maxlen=s.rolling_window,
            )
        else:
            # v2 checkpoints stored no true window: recent_correct was an
            # all-time hit counter (its decay was a no-op) and recent_total
            # capped at rolling_window, so they cannot rebuild a window.
            # Seed a pessimistic window from the lifetime hit-rate instead.
            hits_all = int(st.get("directional_hits", 0))
            miss_all = int(st.get("directional_misses", 0))
            rt = int(st.get("recent_total", 0))
            denom = hits_all + miss_all
            if denom > 0 and rt > 0:
                rate = hits_all / denom
                total = min(rt, s.rolling_window)
                n_hit = int(round(rate * total))
                s.recent_outcomes = deque(
                    [0] * (total - n_hit) + [1] * n_hit, maxlen=s.rolling_window
                )
        return m
