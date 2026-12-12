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


def test_one_minute_history_loads_in_chunks_with_gaps_and_nulls(tmp_path, monkeypatch):
    import sqlite3
    import numpy as np
    from app import minutes
    from app.db import engine as db_engine
    db = db_engine.url.database
    con = sqlite3.connect(db)
    con.execute("delete from minute_candles where symbol = 'ZZZ/USD'")
    rows = [("ZZZ/USD", 1_700_000_000 + i * 60, 1.0 + i, 2.0, 0.5, 1.5 + i, None if i % 7 == 0 else 3.0) for i in range(450_123)]
    con.executemany("insert into minute_candles (symbol, ts, open, high, low, close, volume) values (?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    df = minutes.load("ZZZ/USD", since=1_700_000_000 + 100 * 60)
    assert len(df) == 450_023 and df["ts"].dtype == np.int64 and int(df["ts"].iloc[0]) == 1_700_000_000 + 6000
    assert np.isnan(df["volume"].iloc[5]) and df["close"].iloc[0] == 101.5, "values and missing volume come through"
    assert minutes.load("NONE/USD").empty and list(minutes.load("NONE/USD").columns) == ["ts", "open", "high", "low", "close", "volume"]


def test_status_and_validate_report_memory():
    from app import runtime
    rt = runtime.info()
    assert rt["started_at"] > 0 and rt["uptime_s"] >= 0 and rt["rss_peak_mb"] > 0
