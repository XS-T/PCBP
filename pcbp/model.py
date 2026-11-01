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
    recent_correct: int = 0      # rolling window counters
    recent_total: int = 0
    rolling_window: int = 200
    accuracy_history: list[float] = field(default_factory=list)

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
    """Ridge-linear online learner with SGD and adaptive regularisation."""

    VERSION = 2

    def __init__(
        self,
        n_features: int = FEATURE_DIM,
        learning_rate: float = 0.02,
        lr_decay: float = 0.9995,
        l2_reg: float = 1e-4,
        seed: int = 7,
    ) -> None:
        self.n_features = n_features
        self.rng = np.random.default_rng(seed)
        self.w = np.zeros(n_features, dtype=float)
        self.b = 0.0
        self.base_lr = learning_rate
        self.lr_decay = lr_decay
        self.lr = learning_rate
        self.l2_reg = l2_reg
        # online standardisation state
        self.f_mean = np.zeros(n_features, dtype=float)
        self.f_m2 = np.zeros(n_features, dtype=float)
        self.f_count = 1e-4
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
        var = self.f_m2 / max(self.f_count - 1.0, 1.0)
        z = (x - self.f_mean) / np.sqrt(var + 1e-8)
        # hard bound keeps any early-sample degenerate scaling from exploding
        return np.clip(z, -10.0, 10.0)

    # ------------------------------------------------------------------
    def predict(self, x: np.ndarray) -> float:
        """Predict next-horizon log-return (does not train)."""
        z = self._standardise(np.asarray(x, dtype=float), update=False)
        self.stats.n_predictions += 1
        return float(np.dot(self.w, z) + self.b)

    def predict_scaled(self, z: np.ndarray) -> float:
        return float(np.dot(self.w, z) + self.b)

    # ------------------------------------------------------------------
    def update(self, x: np.ndarray, actual: float) -> dict:
        """SGD update from a realised outcome. Returns step diagnostics."""
        z = self._standardise(np.asarray(x, dtype=float), update=True)
        pred = self.predict_scaled(z)
        err = float(np.clip(actual - pred, -5.0, 5.0))

        # gradient of 0.5*(err^2) + 0.5*l2*||w||^2
        self.w += self.lr * (err * z - self.l2_reg * self.w)
        self.b += self.lr * err
        # safety: bound the weight vector (guards against pathological runs)
        w_norm = float(np.linalg.norm(self.w))
        if w_norm > 50.0:
            self.w *= 50.0 / w_norm

        self.lr = max(self.lr * self.lr_decay, 1e-5)
        self.stats.n_updates += 1

        # outcome bookkeeping (direction = sign agreement with nonzero pred)
        hit = (pred > 0) == (actual > 0)
        if hit:
            self.stats.directional_hits += 1
            self.stats.recent_correct += 1
        else:
            self.stats.directional_misses += 1
        self.stats.recent_total += 1
        if self.stats.recent_total > self.stats.rolling_window:
            # approximate sliding window: subtract oldest via stored history
            self.stats.recent_total = self.stats.rolling_window
            # keep counters bounded: drop hits proportionally
            if self.stats.recent_correct > 0:
                self.stats.recent_correct = min(
                    self.stats.recent_correct,
                    int(round(self.stats.recent_correct * self.stats.rolling_window / (self.stats.rolling_window + 1))),
                )
        self.stats.mae_sum += abs(err)
        self.stats.mse_sum += err * err

        self._tune_counter += 1
        if self._tune_counter >= 50:
            self._tune_counter = 0
            self._self_tune()

        return {"err": float(err), "pred": pred, "hit": bool(hit)}

    # ------------------------------------------------------------------
    def _self_tune(self) -> None:
        """Online hyperparameter self-tuning (no AI needed).

        Every 50 updates: if rolling directional accuracy is below 50%
        the environment is noise-dominated -> increase regularisation
        (shrink weights toward 0) and soften the learning rate so the
        model stays stable instead of chasing noise.
        """
        acc = self.stats.rolling_accuracy
        if self.stats.recent_total < 25:
            return
        if acc < 0.45:
            self.l2_reg = min(self.l2_reg * 1.5, 1e-1)
            self.w *= 0.98
            self.lr = max(self.lr * 0.9, 5e-5)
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
        return {
            "version": self.VERSION,
            "saved_at": time.time(),
            "n_features": self.n_features,
            "w": self.w.tolist(),
            "b": self.b,
            "lr": self.lr,
            "base_lr": self.base_lr,
            "lr_decay": self.lr_decay,
            "l2_reg": self.l2_reg,
            "f_mean": self.f_mean.tolist(),
            "f_m2": self.f_m2.tolist(),
            "f_count": self.f_count,
            "stats": {
                "n_updates": self.stats.n_updates,
                "n_predictions": self.stats.n_predictions,
                "directional_hits": self.stats.directional_hits,
                "directional_misses": self.stats.directional_misses,
                "mae_sum": self.stats.mae_sum,
                "mse_sum": self.stats.mse_sum,
                "recent_correct": self.stats.recent_correct,
                "recent_total": self.stats.recent_total,
                "rolling_window": self.stats.rolling_window,
                "accuracy_history": self.stats.accuracy_history[-200:],
            },
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OnlineModel":
        m = cls(
            n_features=int(d["n_features"]),
            learning_rate=float(d.get("base_lr", 0.02)),
            lr_decay=float(d.get("lr_decay", 0.9995)),
            l2_reg=float(d.get("l2_reg", 1e-4)),
        )
        m.w = np.array(d["w"], dtype=float)
        m.b = float(d["b"])
        m.lr = float(d.get("lr", m.base_lr))
        m.f_mean = np.array(d["f_mean"], dtype=float)
        m.f_m2 = np.array(d["f_m2"], dtype=float)
        m.f_count = float(d.get("f_count", 1.0))
        st = d.get("stats", {})
        s = m.stats
        s.n_updates = int(st.get("n_updates", 0))
        s.n_predictions = int(st.get("n_predictions", 0))
        s.directional_hits = int(st.get("directional_hits", 0))
        s.directional_misses = int(st.get("directional_misses", 0))
        s.mae_sum = float(st.get("mae_sum", 0.0))
        s.mse_sum = float(st.get("mse_sum", 0.0))
        s.recent_correct = int(st.get("recent_correct", 0))
        s.recent_total = int(st.get("recent_total", 0))
        s.rolling_window = int(st.get("rolling_window", 200))
        s.accuracy_history = list(st.get("accuracy_history", []))
        return m
