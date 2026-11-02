"""Z.AI GLM-5.3 assist client (optional).

The bot is fully self-learning WITHOUT this module. When a Z.AI API key
is present and enabled, GLM-5.3 acts as an optional "brain boost":

- analyses recent performance summaries the bot produces
- proposes bounded hyperparameter tweaks and regime notes
- every proposal is validated against hard clamps before being applied

Design rules:
- never required: bot runs fine with no key / no network
- read-only market access: it only sees aggregate statistics, never keys
- proposals are clamped to safe ranges; invalid advice is discarded
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .config import require_https

# cap response-body reads (audit F9): GLM completions are far below this
MAX_RESPONSE_BYTES = 5 * 1024 * 1024


@dataclass
class GLMAdvice:
    ok: bool
    raw: str = ""
    notes: str = ""
    suggested_lr_multiplier: float | None = None
    suggested_l2: float | None = None
    suggested_confidence_threshold: float | None = None
    regime: str = ""
    error: str = ""


SYSTEM_PROMPT = (
    "You are the tuning assistant for an online-learning crypto trading bot. "
    "You will receive aggregate performance statistics. Respond ONLY with a JSON "
    "object with optional keys: notes (string), regime (one of trending|mean_reverting|"
    "volatile|quiet), suggested_lr_multiplier (float 0.5..2.0), suggested_l2 (float "
    "1e-6..1e-1), suggested_confidence_threshold (float 0.0005..0.01). No prose."
)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _parse_advice(raw: str) -> GLMAdvice:
    adv = GLMAdvice(ok=False, raw=raw)
    txt = raw.strip()
    # tolerate code fences
    if txt.startswith("```"):
        txt = txt.strip("`")
        if txt.lower().startswith("json"):
            txt = txt[4:]
        txt = txt.strip()
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        adv.error = "unparseable response"
        return adv
    if not isinstance(obj, dict):
        adv.error = "response not an object"
        return adv
    adv.ok = True
    adv.notes = str(obj.get("notes", ""))[:500]
    adv.regime = str(obj.get("regime", ""))
    if adv.regime not in {"trending", "mean_reverting", "volatile", "quiet"}:
        adv.regime = ""
    try:
        adv.suggested_lr_multiplier = clamp(float(obj["suggested_lr_multiplier"]), 0.5, 2.0)
    except (KeyError, TypeError, ValueError):
        pass
    try:
        adv.suggested_l2 = clamp(float(obj["suggested_l2"]), 1e-6, 1e-1)
    except (KeyError, TypeError, ValueError):
        pass
    try:
        adv.suggested_confidence_threshold = clamp(
            float(obj["suggested_confidence_threshold"]), 5e-4, 1e-2
        )
    except (KeyError, TypeError, ValueError):
        pass
    return adv


class GLMClient:
    """Minimal OpenAI-compatible chat client for Z.AI's GLM endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://api.z.ai/api/paas/v4",
        model: str = "glm-5.3",
        timeout_seconds: float = 30.0,
        max_tokens: int = 1024,
    ) -> None:
        self.api_key = api_key or ""
        # F8 fix: the Bearer API key must never transit plaintext http.
        self.base_url = require_https(base_url.rstrip("/"), "glm base_url")
        self.model = model
        self.timeout = timeout_seconds
        self.max_tokens = max_tokens

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    # ------------------------------------------------------------------
    def ask_for_tuning_advice(self, performance: dict[str, Any]) -> GLMAdvice:
        """Ask GLM-5.3 for bounded tuning advice given performance stats."""
        if not self.available:
            return GLMAdvice(ok=False, error="no api key configured")
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(performance)[:6000]},
            ],
            "temperature": 0.2,
            "max_tokens": self.max_tokens,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read(MAX_RESPONSE_BYTES).decode("utf-8"))
        except urllib.error.HTTPError as e:
            return GLMAdvice(ok=False, error=f"http {e.code}")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return GLMAdvice(ok=False, error=f"network: {type(e).__name__}")
        except json.JSONDecodeError:
            return GLMAdvice(ok=False, error="bad json from endpoint")
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return GLMAdvice(ok=False, error="unexpected response shape")
        return _parse_advice(str(content))
