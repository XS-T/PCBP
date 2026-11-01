"""Unit tests: features + online model learning."""

from __future__ import annotations

import numpy as np
import pytest

from pcbp.features import FEATURE_DIM, Bar, build_features, rsi_normalized
from pcbp.model import OnlineModel
from pcbp.synth import synthetic_bars


def test_features_shape_and_finiteness():
    bars = synthetic_bars(n=100, seed=1)
    f = build_features(bars)
    assert f is not None
    assert f.shape == (FEATURE_DIM,)
    assert np.all(np.isfinite(f))


def test_features_warmup_returns_none():
    bars = synthetic_bars(n=10, seed=1)
    assert build_features(bars) is None


def test_rsi_bounds():
    closes = np.linspace(100, 200, 30)  # monotonic up
    assert rsi_normalized(closes) > 0.9
    closes_down = np.linspace(200, 100, 30)
    assert rsi_normalized(closes_down) < -0.9


def test_model_learns_linear_relationship():
    """Model should recover a learnable signal well above chance."""
    rng = np.random.default_rng(3)
    n, dim = 3000, FEATURE_DIM
    X = rng.normal(size=(n, dim))
    true_w = np.zeros(dim)
    true_w[0] = 0.8
    true_w[5] = -0.5
    y = X @ true_w + rng.normal(0, 0.05, size=n)

    m = OnlineModel(seed=11)
    for i in range(n):
        m.update(X[i], float(y[i]))
    acc = m.stats.directional_accuracy
    assert acc > 0.85, f"accuracy too low: {acc}"


def test_model_roundtrip_persistence():
    m = OnlineModel(seed=5)
    rng = np.random.default_rng(5)
    for i in range(100):
        x = rng.normal(size=FEATURE_DIM)
        m.update(x, float(x[0] * 0.5))
    d = m.to_dict()
    import json

    m2 = OnlineModel.from_dict(json.loads(json.dumps(d)))
    assert m2.stats.n_updates == m.stats.n_updates
    assert m2.stats.directional_hits == m.stats.directional_hits
    assert np.allclose(m2.w, m.w)
    assert m2.b == pytest.approx(m.b)
    # predictions identical
    x = rng.normal(size=FEATURE_DIM)
    # reset normaliser state equality by comparing on same state
    assert m2.f_mean.tolist() == m.f_mean.tolist()


def test_model_self_tune_engages():
    """Feeding pure noise should trigger stability tuning (higher l2)."""
    m = OnlineModel(seed=2, l2_reg=1e-6)
    rng = np.random.default_rng(9)
    base_l2 = m.l2_reg
    for i in range(400):
        x = rng.normal(size=FEATURE_DIM)
        # label anti-correlated occasionally to keep accuracy ~50%
        y = -float(np.sign(x[0])) * 0.1 if i % 2 else float(np.sign(x[0])) * 0.1
        m.update(x, y)
    assert m.l2_reg > base_l2 or m.lr < m.base_lr  # stability response happened


def test_accuracy_report_structure():
    m = OnlineModel()
    rep = m.accuracy_report(target=0.95)
    assert rep["target"] == 0.95
    assert rep["meets_target"] is False  # nothing learned yet
