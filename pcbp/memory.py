"""Memory: persistent journal + model checkpoints.

The bot "remembers" across restarts via:
- window_<sym>.json  — rolling feature window per symbol
- model_<sym>.json   — full online-model state (weights, stats, normaliser)
- journal.jsonl      — append-only event log (predictions, trades, tuning)

Everything lives under data_dir (default ./data). Secrets never stored.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
import time
from typing import Any

import numpy as np

from .model import OnlineModel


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
            return list(data.get("bars", []))
        except (OSError, json.JSONDecodeError):
            return []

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
            out = data.get("pending", [])
            return out if isinstance(out, list) else []
        except (OSError, json.JSONDecodeError):
            return []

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
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            return None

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
        except OSError:
            try:
                os.unlink(tmp)
            except OSError:
                pass
