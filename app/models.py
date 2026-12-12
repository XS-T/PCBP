"""Model zoo for the market model.

NeuralNet — a multi-layer perceptron (feed-forward neural network, ReLU, Adam). Trained one epoch at a time
            so every epoch's training loss, validation loss and validation AUC are recorded (the learning
            curve shown on the dashboard). Early stopping keeps the weights from the best validation epoch.
GBM       — histogram gradient-boosted trees (the original model).
Ensemble  — weighted blend of the two; the weight is learned on validation data.

All classes expose predict_proba(DataFrame) and pickle cleanly with joblib.
"""
import copy
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier

from .features import BASE_FEATURES


def _auc(y, p):
    try:
        return float(roc_auc_score(y, p))
    except ValueError:
        return 0.5


def _wlogloss(y, p, w=None):
    return float(log_loss(y, np.clip(p, 1e-5, 1 - 1e-5), sample_weight=w, labels=[0, 1]))


class NeuralNet:
    kind = "neural"

    def __init__(self, hidden=(32, 16), alpha=3e-2, lr=1e-4, batch=256, seed=42):
        self.hidden, self.alpha, self.lr, self.batch, self.seed = hidden, alpha, lr, batch, seed
        self.med = self.mu = self.sd = None
        self.net = None
        self.best_epoch = None
        self.curve = []

    # --- preprocessing: median-impute, standardise, clip outliers (NNs hate unscaled/NaN inputs) ---
    def _prep_fit(self, X):
        X = np.asarray(X, dtype=float)
        with warnings.catch_warnings():  # an input with no values yet (e.g. minutes still downloading) -> 0
            warnings.simplefilter("ignore", RuntimeWarning)
            self.med = np.nanmedian(X, axis=0)
        self.med = np.where(np.isnan(self.med), 0.0, self.med)
        Xi = np.where(np.isnan(X), self.med, X)
        self.mu, self.sd = Xi.mean(axis=0), Xi.std(axis=0)
        self.sd = np.where(self.sd < 1e-12, 1.0, self.sd)

    def _prep(self, X):
        X = np.asarray(X, dtype=float)
        X = np.where(np.isnan(X), self.med, X)
        return np.clip((X - self.mu) / self.sd, -5, 5)

    def _new_net(self):
        return MLPClassifier(hidden_layer_sizes=self.hidden, activation="relu", solver="adam", alpha=self.alpha,
                             learning_rate_init=self.lr, batch_size=self.batch, random_state=self.seed,
                             max_iter=1, shuffle=True)

    def fit(self, X, y, sample_weight=None, X_val=None, y_val=None, max_epochs=200, patience=20,
            on_epoch=None, epochs=None):
        """Epoch-by-epoch training. With a validation set: early stopping on validation loss, best weights kept.
        Without one (final refit on all data): runs exactly `epochs` epochs."""
        if hasattr(X, "columns"):
            self.features_ = list(X.columns)
        if X_val is None:
            self._prep_fit(X)
        else:
            self._prep_fit(np.vstack([np.asarray(X, float), np.asarray(X_val, float)]))
        Xs, y = self._prep(X), np.asarray(y).astype(int)
        w = None if sample_weight is None else np.asarray(sample_weight, float)
        Xv = self._prep(X_val) if X_val is not None else None
        yv = np.asarray(y_val).astype(int) if y_val is not None else None
        rng = np.random.default_rng(self.seed)
        sub = rng.choice(len(Xs), size=min(len(Xs), 20000), replace=False)  # for a cheap train-loss estimate
        self.net, self.curve = self._new_net(), []
        best, best_loss, bad = None, np.inf, 0
        n_epochs = epochs or max_epochs
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for ep in range(1, n_epochs + 1):
                self.net.partial_fit(Xs, y, sample_weight=w, classes=np.array([0, 1]))
                row = {"epoch": ep,
                       "train_loss": _wlogloss(y[sub], self.net.predict_proba(Xs[sub])[:, 1],
                                               None if w is None else w[sub])}
                if Xv is not None:
                    pv = self.net.predict_proba(Xv)[:, 1]
                    row["val_loss"], row["val_auc"] = _wlogloss(yv, pv), _auc(yv, pv)
                self.curve.append(row)
                if on_epoch:
                    on_epoch(row, n_epochs)
                if Xv is None:
                    continue
                if row["val_loss"] < best_loss - 1e-5:
                    best, best_loss, bad, self.best_epoch = copy.deepcopy(self.net), row["val_loss"], 0, ep
                else:
                    bad += 1
                    if bad >= patience:
                        break
        if best is not None:
            self.net = best
        if self.best_epoch is None:
            self.best_epoch = len(self.curve)
        return self

    def predict_proba(self, X):
        X = X[getattr(self, "features_", BASE_FEATURES)] if hasattr(X, "columns") else X
        return self.net.predict_proba(self._prep(X))


def make_gbm():
    return HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.04, max_leaf_nodes=24, min_samples_leaf=80, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.15, n_iter_no_change=30, random_state=42)


class GBM:
    kind = "gbm"

    def __init__(self):
        self.model = make_gbm()

    def fit(self, X, y, sample_weight=None, **_):
        if hasattr(X, "columns"):
            self.features_ = list(X.columns)
            empty = X.columns[X.isna().all()]
            if len(empty):  # an input with no values at all yet (e.g. an advisor not connected): constant 0
                X = X.copy()
                X[empty] = 0.0
        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        # models remember their own input columns; models saved before they did were trained on the base list
        X = X[getattr(self, "features_", BASE_FEATURES)] if hasattr(X, "columns") else X
        return self.model.predict_proba(X)


class Ensemble:
    """p = w * neural + (1 - w) * gbm, with w learned on validation data."""
    kind = "ensemble"

    def __init__(self, nn: NeuralNet, gbm: GBM, w_nn: float):
        self.nn, self.gbm, self.w_nn = nn, gbm, float(w_nn)

    def predict_proba(self, X):
        p = self.w_nn * self.nn.predict_proba(X)[:, 1] + (1 - self.w_nn) * self.gbm.predict_proba(X)[:, 1]
        return np.column_stack([1 - p, p])

    @property
    def curve(self):
        return self.nn.curve


def best_blend_weight(y, p_nn, p_gbm):
    """Pick the neural-net share (0..1) that minimises validation log loss."""
    grid = np.linspace(0, 1, 11)
    losses = [_wlogloss(y, w * p_nn + (1 - w) * p_gbm) for w in grid]
    return float(grid[int(np.argmin(losses))])


def model_X(model, X, fallback=None):
    """The columns this model was trained on, from a table that may hold more: a wrapper's own list, else what
    scikit-learn recorded at fit time (models from before the multi-timeframe view were plain estimators on the
    30 base features), else `fallback`."""
    if not hasattr(X, "columns"):
        return X
    cols = getattr(model, "features_", None)
    if not cols:
        names = getattr(model, "feature_names_in_", None)
        cols = list(names) if names is not None else None
    if not cols:
        return X[fallback] if fallback is not None else X
    return X.reindex(columns=list(cols))  # an input the table no longer has counts as unknown (NaN), not a crash
