"""Layered configuration with hard safety interlocks.

Trading mode rules:
- Default mode is PAPER. Always.
- LIVE requires ALL of:
  1. config file:  trading_mode: live
  2. environment:  PCBP_ALLOW_LIVE=yes
  3. CLI flag:     --i-understand-live-risk
  4. ack file:     <data_dir>/LIVE_RISK_ACKNOWLEDGED containing "I ACCEPT LIVE TRADING RISK"
If any interlock is missing, the bot silently falls back to PAPER and logs why.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LIVE_ACK_MARKER = "I ACCEPT LIVE TRADING RISK"

# canonical bar intervals -> seconds
BAR_INTERVALS: dict[str, float] = {
    "1Min": 60.0,
    "5Min": 300.0,
    "15Min": 900.0,
    "1Hour": 3600.0,
    "1Day": 86400.0,
}


def normalize_bar_interval(value: Any) -> str:
    """Coerce user config into a canonical Alpaca timeframe string.

    Accepts canonical ('1Hour'), case-insensitive ('15min'), short
    ('1h', '5m'), numeric-seconds (60, 300, '900', '3600s') and falls
    back to the smallest bucket ('1Min') for anything unrecognised —
    YAML users naturally write ``bar_interval: 60`` and that must work.
    """
    seconds: float | None = None
    if isinstance(value, bool):
        return "1Min"
    if isinstance(value, (int, float)):
        seconds = float(value)
    else:
        s = str(value).strip().lower()
        aliases = {
            "1min": 60.0, "1m": 60.0,
            "5min": 300.0, "5m": 300.0,
            "15min": 900.0, "15m": 900.0,
            "1hour": 3600.0, "1h": 3600.0, "hour": 3600.0,
            "1day": 86400.0, "1d": 86400.0, "day": 86400.0,
        }
        if s in aliases:
            seconds = aliases[s]
        else:
            num = s.rstrip("s")
            try:
                seconds = float(num)
            except ValueError:
                return "1Min"
    if seconds <= 0:
        return "1Min"
    best = "1Min"
    for name, secs in BAR_INTERVALS.items():
        if seconds + 1e-9 >= secs:
            best = name
    return best


class TradingModeError(RuntimeError):
    """Raised when live trading is requested without complete acknowledgement."""


@dataclass
class TradingMode:
    PAPER = "paper"
    LIVE = "live"


@dataclass
class GLMConfig:
    enabled: bool = False
    api_key_env: str = "ZAI_API_KEY"
    base_url: str = "https://api.z.ai/api/paas/v4"
    model: str = "glm-5.3"
    timeout_seconds: float = 30.0
    max_tokens: int = 1024
    tuning_interval_seconds: float = 900.0  # poll GLM every 15 min while looping
    min_learning_updates: int = 100  # learn on our own first, ask GLM later


@dataclass
class BotConfig:
    # --- execution ---
    trading_mode: str = TradingMode.PAPER
    symbols: list[str] = field(default_factory=lambda: ["BTC/USD", "ETH/USD"])
    bar_interval: str = "1Min"
    poll_seconds: float = 60.0

    # --- alpaca ---
    alpaca_paper_url: str = "https://paper-api.alpaca.markets"
    alpaca_live_url: str = "https://api.alpaca.markets"
    alpaca_key_env: str = "ALPACA_API_KEY_ID"
    alpaca_secret_env: str = "ALPACA_API_SECRET_KEY"
    alpaca_data_url: str = "https://data.alpaca.markets"

    # --- learning ---
    # "neural": online neural network with a linear skip path (default). "linear": the original ridge model.
    # Switching either way backs up the old checkpoints to data/models/backup/ and migrates them.
    model_type: str = "neural"
    nn_hidden: list[int] = field(default_factory=lambda: [16, 8])
    learning_rate: float = 0.02
    learning_rate_decay: float = 0.9995
    horizon_bars: int = 5
    l2_reg: float = 1e-4
    confidence_threshold: float = 0.0012  # min |predicted return| to consider trading
    accuracy_target: float = 0.95  # the 95% mission gauge

    # --- costs & fee-aware trade gating ---
    # A round trip costs 2*fee_bps. With rolling directional accuracy p the
    # expected value of a trade is (2p-1)*|pred| - fee_rt, so the minimum
    # tradeable signal is |pred| > fee_rt/(2p-1). While p <= 0.5 (no
    # demonstrated edge) the bot does not trade at all — but it keeps
    # learning on every bar, because learning never depends on trading.
    fee_bps: float = 5.0                 # per-side fee in basis points
    fee_aware_gating: bool = True        # scale the trade threshold with costs + edge
    min_edge_margin: float = 0.0002      # require EV beyond break-even by 2 bps
    gate_warmup_outcomes: int = 50       # rolling outcomes required before gating engages
    # --- multi-timeframe view ---
    # Alongside its own bars, each prediction sees the market on 5m, 15m, 1h, 4h and 1d candles (pcbp/mtf.py).
    # Existing models gain the new inputs with zero weight (backed up first), so nothing learned is lost.
    multi_timeframe: bool = True
    # --- predictions first ---
    # No buying on a coin until its model's predictions have proven accurate: enough graded outcomes, and a
    # direction hit rate above a coin flip both recently and overall. Selling an existing position is always
    # allowed. Each coin unlocks on its own; the journal records every lock/unlock.
    lock_trading_until_proven: bool = True
    unlock_min_outcomes: int = 1000      # graded predictions first (1000 one-minute bars is about 17 hours)
    unlock_min_accuracy: float = 0.53    # rolling direction accuracy needed (0.5 = coin flip)
    # every closed trade also teaches the model (features at entry -> real after-fee result)
    learn_from_trades: bool = True
    trade_lesson_weight: float = 3.0

    # --- risk ---
    max_position_fraction: float = 0.10  # max fraction of equity per symbol
    max_drawdown_fraction: float = 0.20  # kill-switch
    max_open_positions: int = 3
    min_equity: float = 100.0

    # --- paths ---
    data_dir: str = "data"

    # --- glm assist ---
    glm: GLMConfig = field(default_factory=GLMConfig)

    def __post_init__(self) -> None:
        # every construction path (direct, YAML load, overrides) gets a
        # canonical Alpaca timeframe — never trust user input here
        self.bar_interval = normalize_bar_interval(self.bar_interval)
        self._validate_and_clamp()

    def _validate_and_clamp(self) -> None:
        """Clamp hostile/hostile-typo numerics into safe ranges (audit F6).

        Config is operator-owned, but a typo (max_position_fraction: 10
        meaning 10%) must not silently authorise 1000% of equity per
        trade. All fractions clamp to (0, 1]; horizon must be >= 1;
        poll cadence must stay >= 1s.
        """
        def _clamp01(name: str) -> None:
            v = float(getattr(self, name))
            if not math.isfinite(v):
                v = 0.0
            setattr(self, name, min(max(v, 1e-9), 1.0))

        _clamp01("max_position_fraction")
        _clamp01("max_drawdown_fraction")
        _clamp01("min_edge_margin")
        try:
            self.unlock_min_outcomes = max(0, int(self.unlock_min_outcomes))
        except (TypeError, ValueError):
            self.unlock_min_outcomes = 1000
        try:
            acc = float(self.unlock_min_accuracy)
        except (TypeError, ValueError):
            acc = 0.53
        self.unlock_min_accuracy = acc if math.isfinite(acc) and 0.5 <= acc <= 0.9 else 0.53
        try:
            tw = float(self.trade_lesson_weight)
        except (TypeError, ValueError):
            tw = 3.0
        self.trade_lesson_weight = tw if math.isfinite(tw) and 0.0 <= tw <= 10.0 else 3.0
        self.lock_trading_until_proven = bool(self.lock_trading_until_proven)
        self.multi_timeframe = bool(self.multi_timeframe)
        self.learn_from_trades = bool(self.learn_from_trades)
        # min_equity: a nonsensical negative floor would disable the gate
        me = float(self.min_equity)
        self.min_equity = me if (math.isfinite(me) and me >= 0.0) else 0.0
        # horizon_bars: 0 = instant maturity (every prediction trains on
        # itself) — force to at least 1
        try:
            hb = int(self.horizon_bars)
        except (TypeError, ValueError):
            hb = 5
        self.horizon_bars = max(hb, 1)
        # poll_seconds: 0/negative = busy loop; floor at 1 second
        ps = float(self.poll_seconds)
        self.poll_seconds = ps if (math.isfinite(ps) and ps >= 1.0) else 60.0
        mt = str(self.model_type).strip().lower()
        self.model_type = mt if mt in ("neural", "linear") else "neural"
        try:
            hid = [int(h) for h in (self.nn_hidden or [])]
        except (TypeError, ValueError):
            hid = []
        self.nn_hidden = hid if hid and len(hid) <= 4 and all(1 <= h <= 256 for h in hid) else [16, 8]
        # learning rates must stay sane even if hand-edited
        lr = float(self.learning_rate)
        self.learning_rate = min(max(lr, 1e-5), 0.2) if math.isfinite(lr) else 0.02

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> "BotConfig":
        raw: dict[str, Any] = {}
        if path and Path(path).exists():
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    raw = yaml.safe_load(fh) or {}
            except yaml.YAMLError as e:
                raise ValueError(
                    f"invalid YAML in {path}: {str(e).splitlines()[0] if str(e) else e}"
                ) from e
        if not isinstance(raw, dict):
            raise ValueError(f"invalid config {path}: expected a YAML mapping, got {type(raw).__name__}")
        glm_raw = raw.pop("glm", {}) or {}
        if not isinstance(glm_raw, dict):
            raise ValueError("invalid config: 'glm' must be a mapping")
        cfg = cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__ and k != "glm"})
        for k, v in glm_raw.items():
            if hasattr(cfg.glm, k):
                setattr(cfg.glm, k, v)
        if overrides:
            for k, v in overrides.items():
                if k == "glm":
                    for gk, gv in v.items():
                        setattr(cfg.glm, gk, gv)
                elif hasattr(cfg, k):
                    setattr(cfg, k, v)
            cfg.bar_interval = normalize_bar_interval(cfg.bar_interval)
        return cfg

    # ------------------------------------------------------------------
    @property
    def resolved_mode(self) -> str:
        """The mode that will actually run after interlock enforcement.

        F1 fix (security audit): the interlock check returns a 2-tuple
        ``(ok, missing)`` which is ALWAYS truthy as an object — the old
        ``if ... and self.live_interlocks_satisfied():`` therefore
        passed whenever trading_mode == live, handing every
        programmatic caller a LIVE-mode API client with 1/4 interlocks.
        Check the tuple's first element instead. CLI acknowledgement
        cannot be known at property level, so the property is
        conservative: without the full env+ack-file chain it resolves
        to PAPER even if a CLI ack would later be presented.
        """
        if self.trading_mode == TradingMode.LIVE:
            ok, _missing = self.live_interlocks_satisfied()
            if ok:
                return TradingMode.LIVE
        return TradingMode.PAPER

    def live_interlocks_satisfied(self, cli_ack: bool = False) -> tuple[bool, list[str]]:
        """Check every live-trading interlock. Returns (ok, missing)."""
        missing: list[str] = []
        if self.trading_mode != TradingMode.LIVE:
            missing.append("config trading_mode != live (this is fine: paper default)")
            return False, missing
        if os.environ.get("PCBP_ALLOW_LIVE", "").strip().lower() != "yes":
            missing.append("env PCBP_ALLOW_LIVE=yes")
        if not cli_ack:
            missing.append("CLI flag --i-understand-live-risk")
        ack = Path(self.data_dir) / "LIVE_RISK_ACKNOWLEDGED"
        try:
            if not ack.exists() or LIVE_ACK_MARKER not in ack.read_text(encoding="utf-8"):
                missing.append(f"ack file {ack} containing '{LIVE_ACK_MARKER}'")
        except OSError:
            missing.append(f"ack file {ack} readable")
        return (len(missing) == 0), missing

    def require_mode(self, cli_ack: bool = False) -> str:
        """Resolve mode, raising if live was requested but not fully acknowledged."""
        if self.trading_mode == TradingMode.LIVE:
            ok, missing = self.live_interlocks_satisfied(cli_ack=cli_ack)
            if not ok:
                raise TradingModeError(
                    "LIVE mode requested but interlocks missing: " + "; ".join(missing)
                )
            return TradingMode.LIVE
        return TradingMode.PAPER

    # ------------------------------------------------------------------
    def alpaca_base_url(self, mode: str | None = None) -> str:
        m = mode or self.resolved_mode
        return self.alpaca_live_url if m == TradingMode.LIVE else self.alpaca_paper_url

    def alpaca_credentials(self) -> tuple[str, str]:
        key = os.environ.get(self.alpaca_key_env, "")
        secret = os.environ.get(self.alpaca_secret_env, "")
        return key, secret


def require_https(url: str, what: str) -> str:
    """Reject non-https endpoints (audit F8): API keys ride the
    Authorization/APCA headers and must never transit plaintext http.
    """
    if not str(url).startswith("https://"):
        raise ValueError(f"{what} must use https, got: {url}")
    return url
