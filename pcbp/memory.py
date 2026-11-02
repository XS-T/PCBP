"""Memory: persistent journal + model checkpoints.

The bot "remembers" across restarts via:
- window_<sym>.json  — rolling feature window per symbol
- model_<sym>.json   — full online-model state (weights, stats, normaliser)
- pending_<sym>.json — unmatured predictions
- risk_state.json    — kill-switch latch (survives restarts)
- journal.jsonl      — append-only event log (predictions, trades, tuning)

Everything lives under data_dir (default ./data). Secrets never stored.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
import time
from typing import Any

import numpy as np

from .features import FEATURE_DIM
from .model import OnlineModel

# bar entries may use feed keys (t/o/h/l/c) or dataclass keys
# (ts/open/high/low/close/volume) — Bar.from_dict accepts both, so must we
_BAR_KEYS = (("t", "ts"), ("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"))
# pending entries must carry exactly the PendingPrediction fields
_PENDING_KEYS = {
    "symbol": str,
    "ts": (int, float),
    "features": list,
    "predicted_return": (int, float),
    "price_at_predict": (int, float),
    "matures_at": (int, float),
    "horizon_bars": (int, float),
}


def _valid_bar_entry(d: Any) -> bool:
    if not isinstance(d, dict):
        return False
    for short, long in _BAR_KEYS:
        v = d.get(short, d.get(long))
        if v is None:
            return False
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        if not math.isfinite(float(v)):
            return False
    return True


class Memory:
    def __init__(self, data_dir: str | Path = "data", symbol: str = "BTC/USD") -> None:
        self.root = Path(data_dir)
        self.symbol = symbol
        self.models_dir = self.root / "models"
        self.journal_path = self.root / "journal.jsonl"
        self.root.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._symbol_key = self._safe_name(symbol)

    @staticmethod
    def _safe_name(symbol: str) -> str:
        return "".join(c if c.isalnum() else "_" for c in symbol)

    # ------------------------------------------------------------------
    # journal (append-only, JSONL)
    # ------------------------------------------------------------------
    def append_journal(self, event: dict[str, Any]) -> None:
        event = {"ts": time.time(), **event}
        line = json.dumps(event, default=str)
        try:
            with open(self.journal_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            pass

    def read_journal(self, limit: int = 50) -> list[dict]:
        if not self.journal_path.exists():
            return []
        out: list[dict] = []
        try:
            with open(self.journal_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except OSError:
            return []
        return out[-limit:]

    # ------------------------------------------------------------------
    # rolling window memory per symbol
    # ------------------------------------------------------------------
    def window_path(self) -> Path:
        return self.root / f"window_{self._symbol_key}.json"

    def save_window(self, bars: list[dict]) -> None:
        payload = {"symbol": self.symbol, "n": len(bars), "bars": bars[-600:]}
        self._atomic_write_json(self.window_path(), payload)

    def load_window(self) -> list[dict]:
        p = self.window_path()
        if not p.exists():
            return []
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        bars = data.get("bars", []) if isinstance(data, dict) else []
        if not isinstance(bars, list):
            return []
        # F3 fix: drop corrupted entries, keep the good ones — a single
        # truncated entry must not make every restart crash.
        return [b for b in bars if _valid_bar_entry(b)]

    # ------------------------------------------------------------------
    # pending (unmatured) predictions — so learning survives restarts
    # ------------------------------------------------------------------
    def pending_path(self) -> Path:
        return self.root / f"pending_{self._symbol_key}.json"

    def save_pending(self, pendings: list[dict]) -> None:
        self._atomic_write_json(self.pending_path(), {"pending": pendings})

    def load_pending(self) -> list[dict]:
        p = self.pending_path()
        if not p.exists():
            return []
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        pend = data.get("pending", []) if isinstance(data, dict) else []
        if not isinstance(pend, list):
            return []
        out: list[dict] = []
        for d in pend:
            # F3 fix: schema-validate each restored prediction so a wrong-
            # shape/wrong-dim entry is discarded instead of crashing the
            # engine on its next on_bar.
            if not isinstance(d, dict) or set(d.keys()) != set(_PENDING_KEYS.keys()):
                continue
            if not isinstance(d["symbol"], str):
                continue
            try:
                vals = {
                    k: float(d[k])
                    for k in _PENDING_KEYS
                    if k not in ("symbol", "features")
                }
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in vals.values()):
                continue
            feats = d["features"]
            if not isinstance(feats, list) or len(feats) != FEATURE_DIM:
                continue
            try:
                if not all(math.isfinite(float(f)) for f in feats):
                    continue
            except (TypeError, ValueError):
                continue
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # model checkpoints
    # ------------------------------------------------------------------
    def checkpoint_path(self) -> Path:
        return self.models_dir / f"model_{self._symbol_key}.json"

    def save_model(self, model: OnlineModel) -> None:
        self._atomic_write_json(self.checkpoint_path(), model.to_dict())

    def load_model(self) -> OnlineModel | None:
        p = self.checkpoint_path()
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return OnlineModel.from_dict(data)
        except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError):
            # F2/F3: a NaN or malformed checkpoint is discarded — the bot
            # starts from a fresh model instead of crashing forever or
            # poisoning every future prediction.
            return None

    # ------------------------------------------------------------------
    # risk-state persistence (F5: kill switch must survive restarts)
    # ------------------------------------------------------------------
    def risk_state_path(self) -> Path:
        return self.root / "risk_state.json"

    def save_risk_state(self, state: dict[str, Any]) -> None:
        self._atomic_write_json(self.risk_state_path(), state)

    def load_risk_state(self) -> dict[str, Any] | None:
        p = self.risk_state_path()
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        return data

    # ------------------------------------------------------------------
    def _atomic_write_json(self, path: Path, payload: dict) -> None:
        def _default(o: Any) -> Any:
            if isinstance(o, (np.floating, np.integer)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            raise TypeError(f"not serialisable: {type(o)}")

        fd, tmp = tempfile.mkstemp(dir=str(self.root), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, default=_default)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            # F10 fix: never litter data_dir with orphaned .tmp files,
            # whatever the failure (OSError, TypeError from a bad payload…)
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
