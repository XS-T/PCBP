"""GLM live tuning loop: periodically poll GLM-5.3 for bounded advice.

The bot's own learning NEVER depends on this. GLMTuner is a pure
orchestrator: on a fixed cadence it shows GLM aggregate performance
stats, validates + applies the clamped advice, and journals the result.

Failure handling: any network/parse failure backs off exponentially
(up to 8x the base interval) so a flaky endpoint can never stall or
spam the trading loop.
"""

from __future__ import annotations

import time
from typing import Any

from .engine import TradingEngine

MAX_BACKOFF_MULTIPLIER = 8


class GLMTuner:
    def __init__(
        self,
        glm_client: Any,
        engine: TradingEngine,
        interval_seconds: float = 900.0,
        min_learning_updates: int = 100,
        now: float | None = None,
    ) -> None:
        self.glm = glm_client
        self.engine = engine
        self.interval = max(float(interval_seconds), 1.0)
        self.min_updates = int(min_learning_updates)
        self.last_ask = 0.0  # never asked yet -> eligible immediately
        self.next_eligible_at = float(now if now is not None else time.time())
        self.consecutive_failures = 0
        self.successful_polls = 0
        self.last_applied: list[str] = []
        self._clock = time.time

    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return self.glm is not None and bool(getattr(self.glm, "available", False))

    def maybe_poll(self, now: float | None = None) -> list[str] | None:
        """Poll GLM if eligible. Returns applied-change notes, or None.

        Never raises: every failure path degrades to None + backoff.
        """
        if not self.available:
            return None
        t = float(now if now is not None else self._clock())
        if t < self.next_eligible_at:
            return None
        if self.engine.stats.learning_updates < self.min_updates:
            # not enough learning data to be worth GLM's time yet
            self.next_eligible_at = t + self.interval
            return None

        self.last_ask = t
        try:
            advice = self.glm.ask_for_tuning_advice(self.engine.performance_summary())
        except Exception as e:  # noqa: BLE001 — assist must never kill the loop
            self._on_failure(t, f"exception:{type(e).__name__}")
            return None

        if advice is None or not getattr(advice, "ok", False):
            self._on_failure(t, getattr(advice, "error", "unknown") or "unknown")
            return None

        try:
            applied = self.engine.apply_glm_advice(advice)
        except Exception as e:  # noqa: BLE001
            self._on_failure(t, f"apply_failed:{type(e).__name__}")
            return None

        self.consecutive_failures = 0
        self.successful_polls += 1
        self.last_applied = applied
        self.next_eligible_at = t + self.interval
        self._journal(
            {
                "type": "glm_advice",
                "applied": applied,
                "regime": getattr(advice, "regime", ""),
                "notes": getattr(advice, "notes", "")[:200],
                "poll": self.successful_polls,
            }
        )
        return applied

    # ------------------------------------------------------------------
    def _on_failure(self, t: float, reason: str) -> None:
        self.consecutive_failures += 1
        backoff = self.interval * min(2 ** min(self.consecutive_failures, 3), MAX_BACKOFF_MULTIPLIER)
        self.next_eligible_at = t + backoff
        self._journal(
            {
                "type": "glm_advice_failed",
                "reason": str(reason)[:200],
                "consecutive_failures": self.consecutive_failures,
                "backoff_seconds": round(backoff, 1),
            }
        )

    def _journal(self, event: dict) -> None:
        try:
            for mem in self.engine.memories.values():
                mem.append_journal(event)
                break  # journal.jsonl is shared per data_dir
        except Exception:  # noqa: BLE001 — journaling is best-effort
            pass
