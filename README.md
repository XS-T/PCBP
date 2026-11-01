# PCBP — Predictive Crypto Bot Platform

A self-learning Python crypto trading bot that **starts in Alpaca paper trading and stays there until you deliberately unlock live mode** — with hard, layered interlocks.

> **Honest note on the 95% target:** no model can predict crypto prices with 95% directional accuracy on arbitrary markets — that would be a money printer. PCBP treats 95% as a *north-star gauge*: the bot measures its own rolling directional accuracy against the target, reports the gap honestly, and self-tunes (learning rate, regularisation, confidence threshold) to close it. On learnable synthetic regimes it can genuinely reach high accuracy; on real crypto noise it will report what it actually achieves, not what you want to hear.

## What it does

- **Self-learning, with or without AI.** An online (incremental) ridge-SGD model learns from every bar — no GPU, no retraining jobs, no AI key required. Learning never stops.
- **It remembers.** Model weights, normalisation state, per-symbol bar windows and a journal persist to disk (`data/`); restart the bot and it continues where it left off.
- **Alpaca paper-first.** Default mode is paper. Live mode requires four interlocks simultaneously (config + env + CLI flag + signed acknowledgement file). Anything missing → silent fallback to paper with a logged reason.
- **Optional Z.AI GLM-5.3 assist.** When enabled and keyed, GLM-5.3 reviews aggregate performance stats and proposes *bounded* hyperparameter tweaks (clamped to safe ranges; malformed advice is discarded). The bot's learning never depends on it.
- **Risk gates on every order.** Position-size caps, max open positions, minimum equity, confidence threshold and a drawdown kill-switch that latches until a human resets it.
- **Reproducible testing.** Seeded synthetic regime-switching markets (trend / mean-reversion / noise) so CI can prove learning works without any network.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
pip install -e .
```

## Quick start (offline, no keys needed)

```bash
pcbp backtest --bars 2000 --seed 42      # seeded offline backtest
pcbp bench --bars 4000                   # multi-seed accuracy benchmark (honest numbers)
pcbp bench --bars 4000 --shift           # + regime-shift stress test
pcbp run --offline --max-bars 500        # paper-simulator run
pcbp accuracy                            # current model accuracy report
pcbp live-check                          # show live interlock status
```

## Paper trading on Alpaca

1. Create a free account at [app.alpaca.markets](https://app.alpaca.markets) and open the **Paper** account.
2. Copy `.env.example` to `.env`, paste your paper API key/secret.
3. Run:

```bash
pcbp run
```

The bot uses the paper endpoint (`https://paper-api.alpaca.markets`) by default. No live endpoint is ever contacted unless every interlock passes.

## Going live (deliberate, four-step interlock)

Live trading is possible but intentionally hard:

1. `config.yaml`: set `trading_mode: live`
2. Environment: `export PCBP_ALLOW_LIVE=yes`
3. CLI: add `--i-understand-live-risk`
4. Create the acknowledgement file:
   ```bash
   mkdir -p data && printf 'I ACCEPT LIVE TRADING RISK' > data/LIVE_RISK_ACKNOWLEDGED
   ```

Missing any one → the bot runs paper and tells you why (`pcbp live-check` shows status). Live trading can lose real money; the interlocks exist so it can only ever happen on purpose.

## Z.AI GLM-5.3 assist (optional)

```yaml
glm:
  enabled: true
  api_key_env: ZAI_API_KEY   # export ZAI_API_KEY=sk-...
  model: glm-5.3
```

GLM receives only aggregate performance statistics — never keys, never raw credentials. Its advice is JSON with hard clamps (`lr multiplier 0.5–2.0`, `l2 1e-6–1e-1`, `confidence threshold 5e-4–1e-2`); anything outside range or unparseable is discarded. Without a key the bot keeps learning exactly the same way.

## Architecture

```
pcbp/
  config.py    layered config + live interlocks
  features.py  scale-free feature engineering (12 dims)
  model.py     online ridge-SGD learner + self-tuning + persistence (v3)
  memory.py    journal + rolling windows + model checkpoints
  engine.py    decision loop: predict → risk gate → execute → learn
  risk.py      position caps, drawdown kill-switch
  paper.py     offline paper broker simulator
  alpaca.py    Alpaca REST client (paper default)
  glm.py       optional GLM-5.3 assist client with clamped advice
  tuner.py     GLM live tuning loop (backoff, never blocks learning)
  synth.py     seeded synthetic markets for reproducible tests
  bench.py     multi-seed benchmark + regime-shift stress harness
  cli.py       run / backtest / bench / accuracy / live-check / reset-kill
tests/         pytest suite (config, model, engine, risk, glm, tuner, bench, cli)
```

## Development

```bash
pytest                  # full suite
pytest tests/test_model.py -q
coverage run -m pytest && coverage report
```

CI runs the full test matrix on every PR (see `.github/workflows/ci.yml`).

## Status

- [x] Online self-learning model with persistence
- [x] Paper broker simulator + Alpaca paper client
- [x] Risk gates + drawdown kill-switch
- [x] Live-mode interlocks
- [x] GLM-5.3 assist (optional, clamped)
- [x] Seeded reproducible backtests + pytest suite
- [ ] Alpaca live data feed wiring (bars currently synthetic in `run`)
- [ ] Security audit + regression test handoff
- [ ] Frontend dashboard
- [ ] Production readiness review

**Not financial advice. Paper-first by design. Use at your own risk.**
