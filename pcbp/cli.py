"""PCBP command-line interface.

Usage:
  python -m pcbp run            --config config.yaml [--max-bars N] [--loop]
  python -m pcbp backtest       --bars 2000 --seed 42
  python -m pcbp bench          --bars 4000 --seeds 101,202 [--shift]
  python -m pcbp accuracy       --report data/
  python -m pcbp dashboard      [--host 127.0.0.1] [--port 8501]
  python -m pcbp regression     [--skip-pytest]   (full regression gate)
  python -m pcbp live-check     --i-understand-live-risk   (explains interlocks)
  python -m pcbp reset-kill     (reset drawdown kill switch)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import __version__
from .alpaca import AlpacaError  # stdlib-only module; safe to import eagerly
from .config import LIVE_ACK_MARKER, BotConfig, TradingMode, TradingModeError
from .engine import TradingEngine
from .features import Bar
from .glm import GLMAdvice, GLMClient
from .paper import PaperBroker


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = BotConfig.load(args.config)
    mode = cfg.require_mode(cli_ack=args.i_understand_live_risk)
    print(f"[pcbp] mode={mode} symbols={cfg.symbols}")

    glm: GLMClient | None = None
    if cfg.glm.enabled:
        import os

        key = os.environ.get(cfg.glm.api_key_env, "")
        glm = GLMClient(
            api_key=key,
            base_url=cfg.glm.base_url,
            model=cfg.glm.model,
            timeout_seconds=cfg.glm.timeout_seconds,
            max_tokens=cfg.glm.max_tokens,
        )
        print(f"[pcbp] GLM assist enabled (available={glm.available})")

    broker: object
    if mode == TradingMode.PAPER and args.offline:
        broker = PaperBroker()
        print("[pcbp] using offline paper simulator (no Alpaca keys needed)")
    else:
        from .alpaca import AlpacaClient  # noqa: F811  local import keeps optional

        broker = AlpacaClient(cfg, mode=mode)

    engine = TradingEngine(cfg, broker, glm_client=glm)
    print(f"[pcbp] engine ready: {len(engine.models)} model(s) loaded from memory")

    if args.loop:
        return _run_loop(cfg, engine, broker, glm, args, offline=isinstance(broker, PaperBroker))
    return _run_batch(cfg, engine, broker, args)


def _run_batch(cfg, engine, broker, args) -> int:
    """One-shot: process a finite batch of bars (synthetic or Alpaca history)."""
    from .synth import synthetic_bars

    bars_fed = 0
    if isinstance(broker, PaperBroker):
        import zlib

        for sym in cfg.symbols:
            seed = zlib.crc32(sym.encode("utf-8")) % 10_000  # stable across processes
            for bar in synthetic_bars(n=args.max_bars or 500, seed=seed):
                broker.mark_price(sym, bar.close)
                engine.on_bar(sym, bar)
                bars_fed += 1
    else:
        from .alpaca import AlpacaClient

        assert isinstance(broker, AlpacaClient)
        tf = cfg.bar_interval  # normalised to a canonical Alpaca timeframe at load
        for sym in cfg.symbols:
            raw = broker.get_bars(sym, timeframe=tf, limit=args.max_bars or 500)
            bars = [Bar.from_dict(d) for d in raw]
            bars.sort(key=lambda b: b.ts)
            print(f"[pcbp] {sym}: fetched {len(bars)} bars from Alpaca")
            for bar in bars:
                engine.on_bar(sym, bar)
                bars_fed += 1
    print(f"[pcbp] processed {bars_fed} bars total")
    report = engine.accuracy_report()
    print(json.dumps(report, indent=2))
    return 0


def _run_loop(cfg, engine, broker, glm, args, offline: bool = False) -> int:
    """Continuous mode: poll every poll_seconds, feed new bars, learn forever.

    Honours --max-iterations (0 = unlimited). Exits cleanly on Ctrl-C,
    persisting memory so the next run continues where this one stopped.

    When GLM assist is enabled, a GLMTuner polls Z.AI on its own slower
    cadence for bounded tuning advice; any GLM failure just backs off —
    the trading/learning loop itself never depends on it.
    """
    import time as _time

    from .alpaca import AlpacaClient
    from .control import Controller, start_api
    from .tuner import GLMTuner

    # Control API (off unless a port AND a token are configured; see pcbp/control.py)
    ctl = Controller(cfg, engine, broker, offline=offline)
    api = start_api(ctl, getattr(args, "api_host", "127.0.0.1"), getattr(args, "api_port", 0),
                    os.environ.get("PCBP_API_TOKEN", ""))
    if ctl.state.paused:
        print("[pcbp] trading is PAUSED (control.json) — still learning; resume from the hub")

    tuner: GLMTuner | None = None
    if glm is not None and glm.available:
        tuner = GLMTuner(
            glm,
            engine,
            interval_seconds=cfg.glm.tuning_interval_seconds,
            min_learning_updates=cfg.glm.min_learning_updates,
        )
        print(
            f"[pcbp] GLM tuning loop active: every {tuner.interval:.0f}s "
            f"after >= {tuner.min_updates} learning updates"
        )

    if cfg.multi_timeframe and isinstance(broker, AlpacaClient):
        # the slow candle sizes (1h, 4h, 1d) from Alpaca, so they don't need weeks of 1-minute bars to warm up
        for sym in cfg.symbols:
            got = engine.seed_mtf(sym, lambda tf, start, s=sym: broker.get_bars(s, timeframe=tf, limit=200, start=start))
            print(f"[pcbp] multi-timeframe view for {sym}: " + ", ".join(f"{k} {v}" for k, v in got.items()))

    iterations = 0
    last_ts: dict[str, float] = {s: 0.0 for s in cfg.symbols}
    print(
        f"[pcbp] loop mode: poll every {cfg.poll_seconds:.0f}s, "
        f"max_iterations={args.max_iterations or 'unlimited'} (Ctrl-C to stop)"
    )
    # Containers stop with SIGTERM (STOPSIGNAL/docker stop). Route it into the
    # existing KeyboardInterrupt path so memory persists before exit — a hard
    # kill would drop the current learning window. main-thread-only API; when
    # not on the main thread (tests) the Ctrl-C path still applies.
    import signal as _signal

    try:
        _signal.signal(_signal.SIGTERM, lambda _s, _f: (_ for _ in ()).throw(KeyboardInterrupt()))
    except ValueError:
        pass
    try:
        while args.max_iterations == 0 or iterations < args.max_iterations:
            for sym in cfg.symbols:
                try:
                    if isinstance(broker, AlpacaClient):
                        # a short window (fresh start, or back after a gap) catches up in one call; then the newest 30
                        limit = 30 if len(engine.windows.get(sym, [])) >= 60 else 200
                        raw = broker.get_bars(sym, timeframe=cfg.bar_interval, limit=limit, raise_errors=True)
                        bars = sorted((Bar.from_dict(d) for d in raw), key=lambda b: b.ts)
                        new = [b for b in bars if b.ts > last_ts[sym]]
                    else:
                        # offline simulator: like a real feed, a poll can return
                        # a small history when the window is short, else 1 bar
                        window = engine.windows.get(sym, [])
                        from .synth import next_synthetic_bars

                        deficit = 40 - len(window)
                        k = min(deficit, 10) if deficit > 0 else 1
                        new = next_synthetic_bars(sym, window, k)
                except Exception as e:  # noqa: BLE001 — loop must survive bad ticks
                    print(f"[pcbp] {sym}: feed error: {e}")
                    ctl.health.error(f"{sym}: feed error: {e}")
                    continue
                for bar in new:
                    try:
                        with ctl.lock:  # the control API reads/changes the engine between bars
                            if isinstance(broker, PaperBroker):
                                broker.mark_price(sym, bar.close)
                            engine.on_bar(sym, bar)
                        last_ts[sym] = bar.ts
                    except Exception as e:  # noqa: BLE001 — F4: one broker/trade error must not kill the loop
                        print(f"[pcbp] {sym}: bar skipped (broker/engine error): {e}")
                        ctl.health.error(f"{sym}: bar skipped: {e}")
                        continue
            iterations += 1
            ctl.health.iterations, ctl.health.last_iteration_at = iterations, _time.time()
            if tuner is not None:
                try:
                    applied = tuner.maybe_poll()
                except Exception:  # noqa: BLE001 — tuner must never kill the loop
                    applied = None
                if applied:
                    print(f"[pcbp] GLM advice applied: {', '.join(applied)}")
            if engine.stats.iterations % 50 == 0:
                rep = engine.accuracy_report()
                print(
                    f"[pcbp] iter {iterations} | bars {engine.stats.iterations} | "
                    f"acc {rep['aggregate_directional_accuracy']:.2%} | "
                    f"trades {rep['trades']} | updates {rep['learning_updates']}"
                )
            ctl.wake.wait(cfg.poll_seconds)  # a control change wakes the loop early
            ctl.wake.clear()
    except KeyboardInterrupt:
        print("\n[pcbp] interrupted — persisting memory before exit")
    try:
        with ctl.lock:
            engine.flush_logs()
    except Exception:  # noqa: BLE001
        pass
    if api is not None:
        api.shutdown()
    report = engine.accuracy_report()
    print(json.dumps(report, indent=2))
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    from .synth import synthetic_bars

    cfg = BotConfig.load(args.config)
    broker = PaperBroker(starting_cash=100_000.0)
    engine = TradingEngine(cfg, broker, glm_client=None)
    print(
        f"[pcbp] backtest bars={args.bars} seed={args.seed} symbols={cfg.symbols} "
        f"starting cash 100000.00"
    )
    t0 = time.time()
    for sym in cfg.symbols:
        for bar in synthetic_bars(n=args.bars, seed=args.seed):
            broker.mark_price(sym, bar.close)
            engine.on_bar(sym, bar)
    dt = time.time() - t0
    acct = broker.get_account()
    report = engine.accuracy_report()
    print(
        f"[pcbp] done in {dt:.2f}s | final equity {acct.equity:,.2f} "
        f"(start 100,000.00) | trades {report['trades']} | vetoed {report['vetoed']} "
        f"| learning updates {report['learning_updates']}"
    )
    print(
        f"[pcbp] directional accuracy {report['aggregate_directional_accuracy']:.2%} "
        f"(target {report['target']:.0%}, met={report['meets_target']})"
    )
    if args.json:
        print(json.dumps(report, indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    """Multi-seed benchmark and/or regime-shift stress with honest numbers."""
    from .bench import format_bench, format_shift, run_benchmark, run_regime_shift

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    exit_code = 0
    if not args.regime_shift_only:
        result = run_benchmark(n_bars=args.bars, seeds=seeds)
        print(format_bench(result))
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
    if args.regime_shift or args.regime_shift_only:
        for seed in seeds:
            r = run_regime_shift(seed=seed, pre_bars=args.bars, post_bars=args.bars)
            print(format_shift(r))
            if args.json:
                print(json.dumps(r.__dict__, indent=2))
            # pass/fail gate: post-shift accuracy must stay above coin flip
            if r.post_shift_accuracy <= 0.50:
                print(
                    f"[pcbp] FAIL: post-shift accuracy {r.post_shift_accuracy:.2%} "
                    f"at or below coin flip for seed {seed}"
                )
                exit_code = 1
    return exit_code


def _cmd_regression(args: argparse.Namespace) -> int:
    """Single regression gate: pytest + bench floor + regime-shift floor."""
    from .regression import run_regression_gate

    return run_regression_gate(skip_pytest=args.skip_pytest)


def _cmd_accuracy(args: argparse.Namespace) -> int:
    cfg = BotConfig.load(args.config)
    engine = TradingEngine(cfg, PaperBroker())
    report = engine.accuracy_report()
    print(json.dumps(report, indent=2))
    return 0


def _cmd_live_check(args: argparse.Namespace) -> int:
    cfg = BotConfig.load(args.config)
    ok, missing = cfg.live_interlocks_satisfied(cli_ack=args.i_understand_live_risk)
    print(f"requested mode: {cfg.trading_mode}")
    print(f"live interlocks satisfied: {ok}")
    for m in missing:
        print(f"  - missing: {m}")
    print(
        "\nLIVE trading requires ALL of:\n"
        "  1. config: trading_mode: live\n"
        "  2. env:    PCBP_ALLOW_LIVE=yes\n"
        "  3. CLI:    --i-understand-live-risk\n"
        f"  4. file:   <data_dir>/LIVE_RISK_ACKNOWLEDGED containing '{LIVE_ACK_MARKER}'\n"
        "Without ALL four, PCBP runs in PAPER mode. This is intentional."
    )
    return 0 if ok else 1


def _cmd_reset_kill(args: argparse.Namespace) -> int:
    from .risk import RiskGate

    cfg = BotConfig.load(args.config)
    # F5: reset through a data_dir-aware gate so the persisted latch file
    # is cleared too — a restart must not re-trip the old kill switch.
    gate = RiskGate(cfg, data_dir=cfg.data_dir)
    gate.reset_kill_switch()
    print(f"[pcbp] kill switch reset (in-memory + persisted latch in {cfg.data_dir}/risk_state.json)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pcbp", description="PCBP crypto bot")
    p.add_argument("--version", action="version", version=f"pcbp {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run the bot loop (paper default)")
    run_p.add_argument("--config", default="config.yaml")
    run_p.add_argument("--max-bars", type=int, default=None)
    run_p.add_argument("--offline", action="store_true", help="use PaperBroker simulator")
    run_p.add_argument("--loop", action="store_true", help="continuous mode: poll forever")
    run_p.add_argument("--max-iterations", type=int, default=0, help="loop iterations (0=unlimited)")
    run_p.add_argument("--i-understand-live-risk", action="store_true")
    run_p.add_argument("--api-port", type=int, default=int(os.environ.get("PCBP_API_PORT", "0") or 0),
                       help="control API port for the hub (0=off; also needs PCBP_API_TOKEN)")
    run_p.add_argument("--api-host", default=os.environ.get("PCBP_API_HOST", "127.0.0.1"),
                       help="control API bind address (default 127.0.0.1; containers use 0.0.0.0 on a private network)")
    run_p.set_defaults(func=_cmd_run)

    bt = sub.add_parser("backtest", help="offline seeded backtest on synthetic bars")
    bt.add_argument("--config", default="config.yaml")
    bt.add_argument("--bars", type=int, default=2000)
    bt.add_argument("--seed", type=int, default=42)
    bt.add_argument("--json", action="store_true")
    bt.set_defaults(func=_cmd_backtest)

    bp = sub.add_parser(
        "bench",
        help="multi-seed accuracy benchmark + regime-shift stress (reproducible)",
    )
    bp.add_argument("--config", default="config.yaml")
    bp.add_argument("--bars", type=int, default=4000, help="bars per seed (and per phase for --shift)")
    bp.add_argument("--seeds", type=str, default="101,202,303,404,505", help="comma-separated seed list")
    bp.add_argument("--shift", dest="regime_shift", action="store_true", help="also run regime-shift stress")
    bp.add_argument("--shift-only", dest="regime_shift_only", action="store_true", help="skip plain benchmark")
    bp.add_argument("--json", action="store_true")
    bp.set_defaults(func=_cmd_bench)

    rg = sub.add_parser(
        "regression",
        help="full regression gate: pytest + bench floor + regime-shift floor",
    )
    rg.add_argument(
        "--skip-pytest", action="store_true",
        help="skip the pytest stage (bench + shift gates only)",
    )
    rg.set_defaults(func=_cmd_regression)

    acc = sub.add_parser("accuracy", help="print current model accuracy report")
    acc.add_argument("--config", default="config.yaml")
    acc.set_defaults(func=_cmd_accuracy)

    lc = sub.add_parser("live-check", help="show live-trading interlock status")
    lc.add_argument("--config", default="config.yaml")
    lc.add_argument("--i-understand-live-risk", action="store_true")
    lc.set_defaults(func=_cmd_live_check)

    rk = sub.add_parser("reset-kill", help="reset drawdown kill switch")
    rk.add_argument("--config", default="config.yaml")
    rk.set_defaults(func=_cmd_reset_kill)

    db = sub.add_parser(
        "dashboard",
        help="local read-only web dashboard (binds 127.0.0.1 by default)",
    )
    db.add_argument("--config", default="config.yaml")
    db.add_argument("--host", default="127.0.0.1", help="default 127.0.0.1 — keep it loopback")
    db.add_argument("--port", type=int, default=8501)
    db.add_argument("--refresh", type=float, default=10.0, help="auto-refresh seconds (0=off)")
    db.add_argument("--open-browser", action="store_true")
    db.set_defaults(func=_cmd_dashboard)

    return p


def _cmd_dashboard(args: argparse.Namespace) -> int:
    from . import dashboard

    cfg = BotConfig.load(args.config)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"[pcbp] WARNING: non-loopback host '{args.host}' — the dashboard "
            "exposes your trading data. Loopback is the safe default."
        )
    dashboard.serve(
        cfg,
        host=args.host,
        port=args.port,
        refresh_seconds=args.refresh,
        open_browser=args.open_browser,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    # README documents a .env workflow (copy .env.example → .env in the
    # directory you run pcbp from). Honour it: load that file if
    # python-dotenv is installed. Never a hard dependency, and real
    # environment variables always win (override=False). The path must be
    # explicit — bare load_dotenv() searches from this module's directory
    # (site-packages / the pcbp package), not the user's cwd.
    try:
        from dotenv import load_dotenv

        load_dotenv(Path.cwd() / ".env", override=False)
    except ImportError:
        pass

    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except TradingModeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except ValueError as e:
        # F10: hostile/invalid config (bad YAML, non-mapping root, bad
        # numerics, non-https URLs) exits with a clean message, not a traceback
        print(f"error: {e}", file=sys.stderr)
        return 2
    except AlpacaError as e:
        # e.g. running `pcbp run` without Alpaca keys: clean message + hint,
        # not a RuntimeError traceback
        print(f"error: {e}", file=sys.stderr)
        print(
            "hint: no Alpaca keys? run offline instead: pcbp run --offline",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
