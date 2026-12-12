"""Alpaca REST client — paper-first with hard interlocks.

Uses only urllib (no SDK dependency). Credentials come exclusively from
environment variables; they are never logged or persisted.

The paper endpoint is the default. The live endpoint is only reachable
when the full live interlock chain passes (see config.require_mode).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from .config import BotConfig, TradingMode, require_https

# cap response-body reads: a hostile/buggy endpoint must not be able to
# exhaust memory (audit F9). Alpaca payloads are far below this.
MAX_RESPONSE_BYTES = 5 * 1024 * 1024


def _to_epoch(t) -> float:
    """Parse Alpaca timestamps (RFC3339 string or epoch) to epoch seconds."""
    if t is None:
        return 0.0
    if isinstance(t, (int, float)):
        v = float(t)
        return v / 1000.0 if v > 1e11 else v
    s = str(t)
    try:
        from datetime import datetime, timezone

        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return 0.0


@dataclass
class AccountState:
    equity: float
    cash: float
    buying_power: float
    positions: dict[str, float]  # symbol -> qty
    mode: str

    def position(self, symbol: str) -> float:
        return self.positions.get(symbol, 0.0)


class AlpacaError(RuntimeError):
    pass


class AlpacaClient:
    def __init__(self, config: BotConfig, mode: str | None = None) -> None:
        self.cfg = config
        if mode is None:
            # F1 fix: never trust resolved_mode alone for a client that can
            # submit real orders — re-run the FULL interlock chain and refuse
            # loudly (TradingModeError) if live was requested without every
            # acknowledgement. The old code read the always-truthy
            # (ok, missing) tuple as a boolean and handed back a LIVE
            # endpoint with 1/4 interlocks.
            mode = config.require_mode()
        elif mode == TradingMode.LIVE:
            # Explicit live mode: the caller consciously stands in for the
            # CLI acknowledgement, but the config+env+ack-file interlocks
            # are still enforced here (defense in depth — the CLI already
            # ran the full 4-interlock check before passing mode="live").
            mode = config.require_mode(cli_ack=True)
        self.mode = mode
        self.base = require_https(config.alpaca_base_url(self.mode), "alpaca_base_url")
        require_https(config.alpaca_data_url, "alpaca_data_url")
        key, secret = config.alpaca_credentials()
        if not key or not secret:
            raise AlpacaError(
                f"missing Alpaca credentials: set {config.alpaca_key_env} and "
                f"{config.alpaca_secret_env}"
            )
        self._headers = {
            "APCA-API-KEY-ID": key,
            "APCA-API-SECRET-KEY": secret,
            "Content-Type": "application/json",
        }

    # ------------------------------------------------------------------
    def _request(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        base: str | None = None,
        headers: dict | None = None,
    ) -> Any:
        url = f"{base or self.base}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            headers=headers or self._headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read(MAX_RESPONSE_BYTES).decode("utf-8")
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except OSError:
                pass
            raise AlpacaError(f"HTTP {e.code} {method} {path}: {detail}") from e
        except urllib.error.URLError as e:
            raise AlpacaError(f"network error {method} {path}: {e.reason}") from e
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw

    # ------------------------------------------------------------------
    def get_account(self) -> AccountState:
        acct = self._request("GET", "/v2/account")
        if not isinstance(acct, dict):
            raise AlpacaError("unexpected account payload")
        positions_list = self._request("GET", "/v2/positions") or []
        positions = {}
        if isinstance(positions_list, list):
            for p in positions_list:
                try:
                    positions[str(p.get("symbol", ""))] = float(p.get("qty", 0) or 0)
                except (TypeError, ValueError):
                    continue
        return AccountState(
            equity=float(acct.get("equity", 0) or 0),
            cash=float(acct.get("cash", 0) or 0),
            buying_power=float(acct.get("buying_power", 0) or 0),
            positions=positions,
            mode=self.mode,
        )

    # ------------------------------------------------------------------
    def get_bars(
        self, symbol: str, timeframe: str = "1Min", limit: int = 200, start: float | None = None,
        raise_errors: bool = False,
    ) -> list[dict]:
        """Fetch the most recent bars from the Alpaca crypto market-data API (v1beta3).

        Alpaca names crypto pairs with a slash ("BTC/USD"); "BTCUSD" returns no bars. Without a start time Alpaca
        answers from the beginning of today (UTC), so `limit` bars would be the first minutes after midnight on
        every call: the start defaults to just far enough back that the newest bars fit within `limit`.

        Returns bar dicts with numeric epoch-seconds timestamps:
        [{"t": epoch, "o": float, "h": float, "l": float, "c": float, "v": float}]
        With raise_errors=True an Alpaca error is raised (the live loop reports it) instead of returning [].
        """
        import datetime as _dt
        import time as _time

        from .config import BAR_INTERVALS

        pair = str(symbol)
        if "/" not in pair and pair.isalnum() and pair.upper().endswith("USD") and len(pair) > 3:
            pair = pair[:-3] + "/" + pair[-3:]  # a legacy "BTCUSD" name -> Alpaca's "BTC/USD"
        sym = urllib.parse.quote(pair, safe="")
        if start is None:
            step = BAR_INTERVALS.get(str(timeframe), 60.0)
            start = _time.time() - max(1, int(limit) - 2) * step
        path = (
            f"/v1beta3/crypto/us/bars?symbols={sym}"
            f"&timeframe={urllib.parse.quote(str(timeframe), safe='')}"
            f"&limit={int(limit)}"
            "&start=" + urllib.parse.quote(
                _dt.datetime.fromtimestamp(float(start), tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), safe="")
        )
        try:
            resp = self._request("GET", path, base=self.cfg.alpaca_data_url)
        except AlpacaError:
            if raise_errors:
                raise
            return []
        bars: list[dict] = []
        if isinstance(resp, dict):
            raw = resp.get("bars", {})
            items = (raw.get(pair) or raw.get(symbol) or raw.get(pair.replace("/", "")) or []) if isinstance(raw, dict) else []
            if isinstance(items, list):
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    try:
                        bars.append(
                            {
                                "t": _to_epoch(it.get("t")),
                                "o": float(it.get("o", 0)),
                                "h": float(it.get("h", 0)),
                                "l": float(it.get("l", 0)),
                                "c": float(it.get("c", 0)),
                                "v": float(it.get("v", 0) or 0),
                            }
                        )
                    except (TypeError, ValueError):
                        continue
        return bars

    # ------------------------------------------------------------------
    def submit_order(
        self,
        symbol: str,
        qty: float,
        side: str,
        order_type: str = "market",
        time_in_force: str = "gtc",
    ) -> dict:
        if qty <= 0:
            raise AlpacaError("qty must be positive")
        body = {
            "symbol": symbol.replace("/", ""),
            "qty": f"{qty:.6f}",
            "side": side,
            "type": order_type,
            "time_in_force": time_in_force,
            "extended_hours": False,
        }
        resp = self._request("POST", "/v2/orders", body)
        if not isinstance(resp, dict):
            raise AlpacaError("unexpected order response")
        return resp

    # ------------------------------------------------------------------
    def close_position(self, symbol: str) -> dict:
        return self._request("DELETE", f"/v2/positions/{symbol.replace('/', '')}") or {}

    # ------------------------------------------------------------------
    def health(self) -> dict:
        try:
            acct = self.get_account()
            return {"ok": True, "mode": self.mode, "equity": acct.equity}
        except AlpacaError as e:
            return {"ok": False, "error": str(e)}
