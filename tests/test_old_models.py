"""A champion trained before the multi-timeframe view (a plain scikit-learn model on the 30 base features, like an
earlier bot's) still predicts and still competes after the inputs grew."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from app.features import BASE_FEATURES, FEATURES
from app.models import model_X


def test_a_plain_old_model_gets_only_its_own_columns():
    rng = np.random.default_rng(0)
    old = pd.DataFrame(rng.normal(size=(300, len(BASE_FEATURES))), columns=BASE_FEATURES)
    y = (old[BASE_FEATURES[0]] > 0).astype(int)
    m = HistGradientBoostingClassifier(max_iter=20).fit(old, y)
    now = pd.DataFrame(rng.normal(size=(5, len(FEATURES))), columns=FEATURES)
    now["y"] = 1  # tables in the learner carry labels and timestamps too
    p = m.predict_proba(model_X(m, now, FEATURES))[:, 1]
    assert p.shape == (5,)
    assert list(model_X(m, now, FEATURES).columns) == list(BASE_FEATURES)


def test_without_a_record_the_fallback_is_used():
    class Bare:
        pass
    now = pd.DataFrame(np.zeros((2, len(FEATURES) + 1)), columns=[*FEATURES, "y"])
    assert list(model_X(Bare(), now, FEATURES).columns) == list(FEATURES)
