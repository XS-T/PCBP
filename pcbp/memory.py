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
import shutil
import tempfile
from pathlib import Path
import time
from typing import Any

import numpy as np

from .features import FEATURE_DIM
from .model import OnlineModel
from .mtf import MTF_DIM
from .neural import DEFAULT_HIDDEN, NeuralOnlineModel, model_kind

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
    # dashboard logs: graded predictions per coin, equity samples (bounded JSONL)
    # ------------------------------------------------------------------
    LOG_MAX_BYTES = 8_000_000   # past this, a log keeps its newest half

    def predictions_path(self) -> Path:
        return self.root / f"predictions_{self._symbol_key}.jsonl"

    def equity_path(self) -> Path:
        return self.root / "equity.jsonl"

    def _append_lines(self, path: Path, rows: list[dict]) -> None:
        try:
            with open(path, "a", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, default=str) + "\n")
            if path.stat().st_size > self.LOG_MAX_BYTES:
                lines = path.read_text(encoding="utf-8").splitlines()
                tmp = path.with_suffix(".tmp")
                tmp.write_text("\n".join(lines[len(lines) // 2:]) + "\n", encoding="utf-8")
                os.replace(tmp, path)
        except OSError:
            pass

    def append_predictions(self, rows: list[dict]) -> None:
        self._append_lines(self.predictions_path(), rows)

    def append_equity(self, rows: list[dict]) -> None:
        self._append_lines(self.equity_path(), rows)

    @staticmethod
    def tail_jsonl(path: Path, limit: int, keep=None, max_bytes: int = 32_000_000) -> list[dict]:
        """The newest `limit` rows of a JSONL file (oldest first), reading backwards so big files stay cheap.
        `keep(row)` filters; reading stops after max_bytes."""
        out: list[dict] = []
        try:
            size = path.stat().st_size
        except OSError:
            return out
        with open(path, "rb") as fh:
            pos, rest, read = size, b"", 0
            while pos > 0 and len(out) < limit and read < max_bytes:
                step = min(1 << 20, pos)
                pos -= step
                fh.seek(pos)
                chunk = fh.read(step) + rest
                read += step
                lines = chunk.split(b"\n")
                rest = lines[0] if pos > 0 else b""
                for line in reversed(lines[1:] if pos > 0 else lines):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                    if keep is None or keep(row):
                        out.append(row)
                        if len(out) >= limit:
                            break
        out.reverse()
        return out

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

    def mtf_path(self) -> Path:
        return self.root / f"mtf_{self._symbol_key}.json"

    def save_mtf(self, state: dict) -> None:
        self._atomic_write_json(self.mtf_path(), state)

    def load_mtf(self) -> dict:
        try:
            return json.loads(self.mtf_path().read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def open_trade_path(self) -> Path:
        return self.root / f"open_trade_{self._symbol_key}.json"

    def save_open_trade(self, entry: dict | None) -> None:
        """The bot's open position's entry (features it saw, price, time), so the closing trade can teach."""
        if entry is None:
            self.open_trade_path().unlink(missing_ok=True)
        else:
            self._atomic_write_json(self.open_trade_path(), entry)

    def load_open_trade(self) -> dict | None:
        p = self.open_trade_path()
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        ok = (isinstance(d, dict) and isinstance(d.get("features"), list)
              and all(isinstance(v, (int, float)) and math.isfinite(v) for v in d["features"])
              and isinstance(d.get("price"), (int, float)) and math.isfinite(d["price"]) and d["price"] > 0)
        return d if ok else None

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
            if not isinstance(d, dict) or not set(_PENDING_KEYS) <= set(d) <= set(_PENDING_KEYS) | {"action", "threshold"}:
                continue
            extra = {}
            try:  # optional, newer: what the bot did on that bar and the gate's threshold
                if "action" in d:
                    extra["action"] = str(d["action"])[:40]
                if "threshold" in d:
                    t = float(d["threshold"])
                    extra["threshold"] = t if math.isfinite(t) else -1.0
            except (TypeError, ValueError):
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
            # 12 base features, or 12 + the multi-timeframe view
            if not isinstance(feats, list) or len(feats) not in (FEATURE_DIM, FEATURE_DIM + MTF_DIM):
                continue
            try:
                if not all(math.isfinite(float(f)) for f in feats):
                    continue
            except (TypeError, ValueError):
                continue
            out.append({**{k: d[k] for k in _PENDING_KEYS}, **extra})
        return out

    # ------------------------------------------------------------------
    # model checkpoints
    # ------------------------------------------------------------------
    def checkpoint_path(self) -> Path:
        return self.models_dir / f"model_{self._symbol_key}.json"

    def save_model(self, model: OnlineModel) -> None:
        self._atomic_write_json(self.checkpoint_path(), model.to_dict())

    def backup_dir(self) -> Path:
        return self.models_dir / "backup"

    def backup_checkpoint(self, reason: str) -> Path | None:
        """Copy the current checkpoint to models/backup/ (never overwrites; keeps its permissions)."""
        p = self.checkpoint_path()
        if not p.exists():
            return None
        self.backup_dir().mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dest = self.backup_dir() / f"{p.stem}.{reason}.{stamp}.json"
        n = 1
        while dest.exists():
            dest = self.backup_dir() / f"{p.stem}.{reason}.{stamp}-{n}.json"
            n += 1
        shutil.copy2(p, dest)
        return dest

    def load_model(self, model_type: str | None = None, hidden: tuple[int, ...] | None = None,
                   n_features: int | None = None) -> OnlineModel | None:
        """Load this coin's model. With model_type ("neural" or "linear") a checkpoint of the other kind is
        migrated: the original file is first copied to models/backup/, then converted. Linear -> neural keeps
        everything it learned and predicts identically at first; neural -> linear keeps its linear path.
        None = load whatever kind the file is."""
        p = self.checkpoint_path()
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            have = model_kind(data)
            want = model_type or have
            if want == "neural":
                model = NeuralOnlineModel.from_dict(data, hidden or DEFAULT_HIDDEN)
            else:
                model = OnlineModel.from_dict(data)
        except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError):
            # F2/F3: a NaN or malformed checkpoint is discarded — the bot
            # starts from a fresh model instead of crashing forever or
            # poisoning every future prediction.
            return None
        if n_features and model.n_features < n_features:
            # new inputs (the multi-timeframe view): back up, then add them with zero weight -> same predictions
            backup = self.backup_checkpoint(f"{model.n_features}-inputs-before-{n_features}")
            old_n = model.n_features
            model.expand_features(n_features)
            self.save_model(model)
            self.append_journal({"type": "model_inputs_added", "symbol": self.symbol, "from": old_n, "to": n_features,
                                 "backup": str(backup.name) if backup else None})
        if want != have:
            backup = self.backup_checkpoint(f"{have}-before-{want}")
            self.save_model(model)  # write the migrated model straight away (the backup holds the original)
            self.append_journal({"type": "model_migrated", "symbol": self.symbol, "from": have, "to": want,
                                 "backup": str(backup.name) if backup else None,
                                 "n_updates": model.stats.n_updates})
        return model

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
