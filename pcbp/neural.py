"""Online self-learning neural network: PCBP's default model.

A small multilayer network (12 inputs -> 16 -> 8 tanh units) trained by SGD one observation at a time, the moment
each prediction's real outcome is known, exactly like the linear model it replaces. On top of the network sits a
linear "skip" path straight from the inputs to the output:

    prediction = w . z + b  +  y_scale * (v . network(z))

Returns are tiny numbers (a 5-minute log return is ~0.001), far too small for a network to learn from directly, so
the network works in units of the typical move: `y_scale` is a slow running estimate of the size of real outcomes,
and the network learns the normalised error.

Why the skip path: an existing linear model migrates into it unchanged. Its weights, normaliser, learning rate,
regularisation and full track record carry over, the network's output weights start at zero, so the migrated
model predicts exactly what the old one did on day one. From there the network learns what the linear model
couldn't: interactions and curves (momentum that only matters when volatility is low, and so on). No restart from
scratch, no lost months of learning.

It keeps everything that made the linear model safe: running standardisation, error clipping, non-finite inputs
skipped, bounded weights, learning-rate decay with a floor, and the same online self-tuning (back off and unlearn
when the rolling accuracy says the world changed).

Pure NumPy; the checkpoint is plain JSON next to the old one (kind = "neural").
"""

from __future__ import annotations

import math

import numpy as np

from .features import FEATURE_DIM
from .model import OnlineModel

DEFAULT_HIDDEN = (16, 8)
DEFAULT_NN_LR = 0.003
MAX_LAYER_NORM = 25.0   # bound every weight matrix, like the linear model's ||w|| <= 50


class NeuralOnlineModel(OnlineModel):
    KIND = "neural"
    NEURAL_VERSION = 1

    def __init__(self, n_features: int = FEATURE_DIM, learning_rate: float = 0.02, lr_decay: float = 0.9995,
                 l2_reg: float = 1e-4, seed: int = 7, lr_floor: float = 0.002,
                 hidden: tuple[int, ...] = DEFAULT_HIDDEN, nn_learning_rate: float = DEFAULT_NN_LR) -> None:
        super().__init__(n_features=n_features, learning_rate=learning_rate, lr_decay=lr_decay, l2_reg=l2_reg,
                         seed=seed, lr_floor=lr_floor)
        self.hidden = tuple(int(h) for h in hidden)
        if not self.hidden or any(h < 1 or h > 256 for h in self.hidden):
            raise ValueError("hidden layer sizes must be 1-256")
        self.nn_lr = float(nn_learning_rate)
        if not (math.isfinite(self.nn_lr) and 0 < self.nn_lr <= 0.05):
            raise ValueError("nn_learning_rate must be in (0, 0.05]")
        sizes = [n_features, *self.hidden]
        # Xavier init for tanh; the output weights start at zero so a fresh (or migrated) network adds nothing
        # until it has learned something
        self.W = [self.rng.normal(0.0, math.sqrt(1.0 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.Bh = [np.zeros(b) for b in self.hidden]
        self.v = np.zeros(self.hidden[-1])
        self._reset_optimizer()
        self.y_scale = 0.0   # running RMS of real outcomes (0 = not seen any yet)
        self.nn_l2 = 1e-5    # the network's own light regularisation (see _apply_gradient)
        self.migrated_from: str | None = None

    def _params(self) -> list[np.ndarray]:
        return [*self.W, *self.Bh, self.v]

    def _reset_optimizer(self) -> None:
        self.sq = [np.zeros_like(p) for p in self._params()]  # RMSprop: running mean of squared gradients

    # ------------------------------------------------------------------
    def _forward(self, z: np.ndarray) -> tuple[list[np.ndarray], float]:
        hs, h = [], z
        for W, B in zip(self.W, self.Bh):
            h = np.tanh(h @ W + B)
            hs.append(h)
        return hs, float(np.dot(self.w, z) + self.b + self.y_scale * np.dot(self.v, hs[-1]))

    def predict_scaled(self, z: np.ndarray) -> float:
        return self._forward(z)[1]

    def network_share(self) -> float:
        """Rough share of the output coming from the network vs the linear path (0..1), by output scale."""
        a = float(np.linalg.norm(self.v)) * self.y_scale
        b = float(np.linalg.norm(self.w))
        return a / (a + b) if a + b > 0 else 0.0

    def update(self, x: np.ndarray, actual: float) -> dict | None:
        if np.isfinite(actual):
            a2 = min(float(actual) ** 2, 25.0)
            self.y_scale = math.sqrt(a2) if self.y_scale <= 0 else math.sqrt(0.999 * self.y_scale ** 2 + 0.001 * a2)
            self.y_scale = max(self.y_scale, 1e-6)
        return super().update(x, actual)

    def _apply_gradient(self, z: np.ndarray, err: float) -> None:
        """One online step. err = actual - prediction (already clipped)."""
        hs, _ = self._forward(z)
        # linear skip path: exactly the linear model's rule (plain SGD, self-tuned lr and l2)
        self._linear_step(z, err)
        self.b += self.lr * err
        # network: learns the error in units of a typical move, with RMSprop steps (online SGD alone is far too
        # slow to find interactions) and its own light l2 — the self-tuner's l2 (up to 0.1 in a noisy stretch)
        # is sized for the linear weights and would erase the network
        en = float(np.clip(err / max(self.y_scale, 1e-6), -5.0, 5.0))
        gv = -en * hs[-1]
        delta = en * self.v * (1.0 - hs[-1] ** 2)
        gW, gB = [None] * len(self.W), [None] * len(self.W)
        for i in range(len(self.W) - 1, -1, -1):
            inp = z if i == 0 else hs[i - 1]
            gW[i], gB[i] = -np.outer(inp, delta), -delta
            if i > 0:
                delta = (self.W[i] @ delta) * (1.0 - hs[i - 1] ** 2)
        lr = self.nn_lr  # RMSprop already adapts each weight's step; a decaying rate would freeze the network
        for p, g, c in zip(self._params(), [*gW, *gB, gv], self.sq):
            g = g + self.nn_l2 * p
            c *= 0.99
            c += 0.01 * g * g
            p -= lr * g / (np.sqrt(c) + 1e-8)
        for W in self.W:
            n = float(np.linalg.norm(W))
            if n > MAX_LAYER_NORM:
                W *= MAX_LAYER_NORM / n
        for vec in (self.w, self.v):
            n = float(np.linalg.norm(vec))
            if n > 50.0:
                vec *= 50.0 / n

    def expand_features(self, n: int) -> int:
        k = super().expand_features(n)
        if k:  # new input rows of the first layer start at zero: the network's output is unchanged
            self.W[0] = np.vstack([self.W[0], np.zeros((k, self.W[0].shape[1]))])
            self.sq[0] = np.vstack([self.sq[0], np.zeros((k, self.sq[0].shape[1]))])
        return k

    def _shrink(self, factor: float) -> None:
        """The self-tuner's "unlearn" when the world flips: shrink what feeds the output (the linear weights and
        the network's output layer). The hidden layers' features are kept, so it can re-learn quickly."""
        super()._shrink(factor)
        self.v *= factor

    def accuracy_report(self, target: float = 0.95) -> dict:
        r = super().accuracy_report(target)
        r.update(kind=self.KIND, hidden=list(self.hidden), network_share=round(self.network_share(), 4))
        return r

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = super().to_dict()
        d.update(kind=self.KIND, neural_version=self.NEURAL_VERSION, hidden=list(self.hidden),
                 nn_learning_rate=self.nn_lr, sq=[c.tolist() for c in self.sq], W=[W.tolist() for W in self.W],
                 Bh=[B.tolist() for B in self.Bh], v=self.v.tolist(), y_scale=self.y_scale,
                 migrated_from=self.migrated_from)
        return d

    @classmethod
    def from_linear(cls, lin: OnlineModel, hidden: tuple[int, ...] = DEFAULT_HIDDEN, seed: int = 7,
                    nn_learning_rate: float = DEFAULT_NN_LR) -> "NeuralOnlineModel":
        """Migrate a linear model: everything it learned carries over and it predicts exactly as before."""
        m = cls(n_features=lin.n_features, learning_rate=lin.base_lr, lr_decay=lin.lr_decay, l2_reg=lin.l2_reg,
                seed=seed, lr_floor=lin.lr_floor, hidden=hidden, nn_learning_rate=nn_learning_rate)
        m.w, m.b, m.lr = lin.w.copy(), float(lin.b), float(lin.lr)
        m.n_linear = lin.n_linear
        m.f_mean, m.f_m2, m.f_count = lin.f_mean.copy(), lin.f_m2.copy(), np.array(lin.f_count, dtype=float).copy()
        m.stats = lin.stats
        m.migrated_from = f"linear v{OnlineModel.VERSION}"
        return m

    @classmethod
    def from_dict(cls, d: dict, hidden: tuple[int, ...] = DEFAULT_HIDDEN) -> "NeuralOnlineModel":
        """Load a neural checkpoint, or migrate a linear one (kind missing / "linear")."""
        lin = OnlineModel.from_dict(d)  # validates and restores the shared parts (and the linear path)
        if d.get("kind") != cls.KIND:
            return cls.from_linear(lin, hidden)
        hid = tuple(int(h) for h in d.get("hidden") or DEFAULT_HIDDEN)
        m = cls.from_linear(lin, hid, nn_learning_rate=float(d.get("nn_learning_rate", DEFAULT_NN_LR)))
        m.migrated_from = d.get("migrated_from")
        sizes = [m.n_features, *hid]
        try:
            W = [np.asarray(x, dtype=float) for x in d["W"]]
            Bh = [np.asarray(x, dtype=float) for x in d["Bh"]]
            v = np.asarray(d["v"], dtype=float)
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"neural checkpoint incomplete: {e}") from e
        if (len(W) != len(hid) or len(Bh) != len(hid)
                or any(w.shape != (a, b) for w, a, b in zip(W, sizes, sizes[1:]))
                or any(B.shape != (b,) for B, b in zip(Bh, hid)) or v.shape != (hid[-1],)
                or not all(np.isfinite(x).all() for x in (*W, *Bh, v))):
            raise ValueError("neural checkpoint contains non-finite/wrong-shape values")
        ys = float(d.get("y_scale", 0.0))
        if not math.isfinite(ys) or ys < 0:
            raise ValueError("neural checkpoint has a bad y_scale")
        m.W, m.Bh, m.v, m.y_scale = W, Bh, v, ys
        m._reset_optimizer()
        try:  # optimizer state is optional (a bad or missing one just restarts the step sizes)
            sq = [np.asarray(x, dtype=float) for x in d.get("sq") or []]
            if len(sq) == len(m.sq) and all(a.shape == b.shape and np.isfinite(a).all() and (a >= 0).all()
                                            for a, b in zip(sq, m.sq)):
                m.sq = sq
        except (TypeError, ValueError):
            pass
        return m


def model_kind(d: dict) -> str:
    return "neural" if d.get("kind") == NeuralOnlineModel.KIND else "linear"
