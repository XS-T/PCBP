"""Trading on Alpaca: orders, fills, fees, slippage, limits and safety stops (against the strict fake Alpaca)."""
import random

from app.alpaca_client import fmt_qty
from app.brokers import alpaca_selftest
from app.db import Trade, get_settings, session, set_setting
from app.engine import engine


def _signal(alpaca, i=0, sym="ETH/USD", prob=0.8):
    return {sym: {"prob": prob, "raw": prob, "price": alpaca.px(sym),
                  "features": {"atr": 60.0, "atr_pct": 0.01 + random.random() * 0.02, "rsi14": 50.0}, "prediction_id": i}}


def _unlimited():
    for k in ("max_total_invested_usd", "max_per_coin_usd", "max_per_trade_usd", "max_daily_spend_usd"):
        set_setting(k, 0)
    set_setting("lock_trading_until_proven", False)  # order mechanics under test; the lockout is in test_gate.py


def test_paper_trade_selftest_passes_every_step(alpaca):
    steps = alpaca_selftest("paper")
    assert steps and all(s["ok"] for s in steps), [s for s in steps if not s["ok"]]
    assert alpaca.st["rejects"] == [], "Alpaca rejected a quantity the bot sent"
    with session() as s:
        assert s.query(Trade).count() == 0, "the self-test must not be recorded as a bot trade"


def test_round_trips_record_real_fees_and_slippage(alpaca, settings_restore):
    set_setting("trading_enabled", True)
    set_setting("use_meta_filter", False)
    _unlimited()
    for i in range(4):
        alpaca.slip = 0.0002 + 0.0001 * i
        engine.entries(get_settings(), _signal(alpaca, i))
        pos = engine.open_positions()
        assert len(pos) == 1, "a strong signal opens one position"
        engine.close_position(pos[0].id, "test exit")
    with session() as s:
        trades = s.query(Trade).order_by(Trade.id).all()
        assert len(trades) == 4
        t = trades[-1]
        assert t.fees > 0 and t.entry_slippage > 0 and t.exit_slippage > 0
        assert t.fee_pending, "a sell's fee posts later on Alpaca"
    engine.reconcile_fees("paper")
    with session() as s:
        assert s.query(Trade).filter(Trade.fee_pending.is_(True)).count() == 0, "CFEE activities settle pending fees"
    assert alpaca.st["rejects"] == []


def test_per_trade_spending_limit_caps_order_size(alpaca, settings_restore):
    set_setting("trading_enabled", True)
    set_setting("use_meta_filter", False)
    _unlimited()
    set_setting("max_per_trade_usd", 300)
    engine.entries(get_settings(), _signal(alpaca, 99))
    pos = engine.open_positions()
    assert len(pos) == 1
    value = pos[0].qty * alpaca.px("ETH/USD")
    assert value <= 300 * 1.01, f"position worth ${value:.2f} breaks the $300 per-trade limit"
    engine.close_position(pos[0].id, "cleanup")


def test_kill_switch_and_pause_block_new_entries(alpaca, settings_restore):
    _unlimited()
    set_setting("use_meta_filter", False)
    set_setting("trading_enabled", True)
    set_setting("kill_switch", True)
    engine.entries(get_settings(), _signal(alpaca, 7))
    assert engine.open_positions() == []
    set_setting("kill_switch", False)
    set_setting("trading_enabled", False)
    engine.entries(get_settings(), _signal(alpaca, 8))
    assert engine.open_positions() == []


def test_weak_signals_do_not_trade(alpaca, settings_restore):
    _unlimited()
    set_setting("use_meta_filter", False)
    set_setting("trading_enabled", True)
    engine.entries(get_settings(), _signal(alpaca, 9, prob=0.51))
    assert engine.open_positions() == []


def test_quantities_are_plain_decimals_rounded_down():
    assert fmt_qty(1e-05) == "0.00001"
    assert fmt_qty(0.123456789999) == "0.123456789"
    assert fmt_qty(2.0) == "2"
    assert "e" not in fmt_qty(3.3e-07).lower()
