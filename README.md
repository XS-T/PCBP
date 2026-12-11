# PCBP — Predictive Crypto Bot Platform

A self-learning Python crypto trading bot that **starts in Alpaca paper trading and stays there until you deliberately unlock live mode** — with hard, layered interlocks.

> **Honest note on the 95% target:** no model can predict crypto prices with 95% directional accuracy on arbitrary markets — that would be a money printer. PCBP treats 95% as a *north-star gauge*: the bot measures its own rolling directional accuracy against the target, reports the gap honestly, and self-tunes (learning rate, regularisation, confidence threshold) to close it. On learnable synthetic regimes it can genuinely reach high accuracy; on real crypto noise it will report what it actually achieves, not what you want to hear.

## What it does

- **Self-learning, with or without AI.** An online neural network learns from every bar — no GPU, no retraining jobs, no AI key required. Learning never stops. (The original linear model is still available: `model_type: linear`.)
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

## Local web dashboard (frontend)

```bash
pcbp dashboard                 # http://127.0.0.1:8501 — loopback only by default
pcbp dashboard --port 8600 --refresh 5 --open-browser
```

A zero-dependency (stdlib `http.server`) read-only window into the bot's brain while it runs or after it stops. It renders **persisted memory only** — model checkpoints (accuracy, learning rate, learning curve vs the 95% target and the 50% coin-flip line), price sparklines from the rolling windows, the journal tail (trades/vetoes/GLM events), and the kill-switch latch state. It never mutates state, never places orders, and serves **only `/`** — probing `/config.yaml` or `/data/...` returns 404. Non-loopback binds print an explicit warning; the trading core stays numpy-only with no node build step.

## Z.AI GLM-5.3 assist (optional)

```yaml
glm:
  enabled: true
  api_key_env: ZAI_API_KEY   # export ZAI_API_KEY=sk-...
  model: glm-5.3
```

GLM receives only aggregate performance statistics — never keys, never raw credentials. Its advice is JSON with hard clamps (`lr multiplier 0.5–2.0`, `l2 1e-6–1e-1`, `confidence threshold 5e-4–1e-2`); anything outside range or unparseable is discarded. Without a key the bot keeps learning exactly the same way.

## The model: an online neural network

Each coin has its own model, and it learns from every prediction the moment the real outcome is known:

```
prediction = w·z + b  +  y_scale × network(z)        z = the 12 features, standardised on the fly
                                                     network = 12 → 16 → 8 tanh units
```

- **Linear skip path:** the `w·z + b` part is exactly the old linear model, trained the same way, with the same self-tuning.
- **The network** learns what a straight line can't: curves and interactions, like momentum that only matters when volatility is low.
  - **Units:** it works in units of a typical move (`y_scale`), since raw 1-minute returns are too small to learn from.
  - **Training:** RMSprop steps, with its own light regularisation.
  - **Unlearning:** in a hostile stretch, the self-tuner shrinks its output layer to unlearn.
- **Safety:** errors are clipped, non-finite inputs are skipped, every weight matrix is bounded, and NaN or wrong-shape checkpoints are rejected.

On PCBP's benchmark (3 seeds × 2,000 bars), direction accuracy is 61.2% for the network vs 60.1% for the linear model, and 65.2% vs 64.6% after a regime shift. On a curved pattern a straight line can't see, it's 87% vs 47% (`tests/test_neural.py`).

**It sees every candle size.** Alongside the 12 features from its own 1-minute bars, each prediction gets the same market on 5m, 15m, 1h, 4h and 1d candles (`pcbp/mtf.py`):
- **What's measured:** for each size, momentum over 1, 4 and 16 candles, volatility, RSI, distance from the 20-candle average, position in the 20-candle range, and unusual volume. That's 40 more inputs.
- **Where the candles come from:** they're built from PCBP's own bars as they arrive. When online, the slow sizes are filled from Alpaca at start, so 1d doesn't need weeks to warm up.
- **No peeking:** only candles that had fully closed count, and a size with stale data gives no opinion.
- **The network uses them, the linear part doesn't:** on the linear part they added noise and cost accuracy (55% in testing).
- **Benchmark:** direction accuracy 68.7% vs 61.3% without the view; after a regime shift, 70.4% vs 63.8%.
- **Existing models:** each is backed up (`model_<coin>.12-inputs-before-52.<time>.json`), then gains the 40 inputs at zero weight, so it predicts exactly as before and learns to use them from there.
- **Setting:** `multi_timeframe: true`.

**Predictions first, then trading.** A coin can't buy until its model's predictions have proven accurate:
- at least 1,000 graded predictions (about 17 hours of 1-minute bars);
- 53%+ direction accuracy on recent ones;
- above 50% overall.

Until then it keeps predicting and learning but places no buys. Selling a position it already holds is always allowed. Each coin unlocks on its own, and the journal records every lock and unlock. Settings: `lock_trading_until_proven`, `unlock_min_outcomes`, `unlock_min_accuracy`.

**It learns from its trades too.** When a position closes (on a sell signal, or closed from the hub), the model gets a lesson: what it saw when it bought, labelled with the real round-trip result after fees on both sides.
- **Weight:** 3× a normal outcome, because it's a real result (`trade_lesson_weight`).
- **Kept apart:** lessons don't touch the prediction track record, so they can't inflate the accuracy that unlocks trading.
- **Survives restarts:** an open position's entry is saved, so it still teaches after a restart.
- **Turning it off:** `learn_from_trades: false`.

**Effect on PCBP's benchmark:** fewer, later trades (8/9/0 per seed vs 23/27/9), because buying waits for proof. Mean direction accuracy is about the same (61.3% vs 61.2%). Post-shift accuracy is 63.8% vs 65.2%: trade lessons from before the shift take a little longer to unlearn.

**Existing models migrate automatically, with a backup.** On start, an old linear checkpoint is:
1. copied untouched to `data/models/backup/model_<coin>.linear-before-neural.<time>.json` (it never overwrites, and keeps the file's permissions);
2. converted: its weights, standardisation, learning rate, regularisation and full track record carry over. The network's output starts at zero, so **the migrated model predicts exactly what the old one did**. It then learns more from there;
3. saved straight away, with a `model_migrated` entry in the journal.

**Going back:** set `model_type: linear` in `config.yaml`. The neural checkpoint is backed up the same way, and its linear path becomes the linear model. You can also copy a backup file back over `model_<coin>.json` with the bot stopped.

Settings (`config.yaml`): `model_type: neural | linear` and `nn_hidden: [16, 8]` (up to 4 layers of 1–256 units).

## Architecture

```
pcbp/
  config.py    layered config + live interlocks
  features.py  scale-free feature engineering (12 dims)
  model.py     online ridge-SGD learner + self-tuning + persistence (v3)
  neural.py    online neural network (default): linear skip path + 16-8 tanh network, migrates linear models
  memory.py    journal + rolling windows + model checkpoints
  engine.py    decision loop: predict → risk gate → execute → learn
  risk.py      position caps, drawdown kill-switch
  paper.py     offline paper broker simulator
  alpaca.py    Alpaca REST client (paper default)
  glm.py       optional GLM-5.3 assist client with clamped advice
  tuner.py     GLM live tuning loop (backoff, never blocks learning)
  synth.py     seeded synthetic markets for reproducible tests
  bench.py     multi-seed benchmark + regime-shift stress harness
  dashboard.py local read-only web dashboard (stdlib, loopback default)
  cli.py       run / backtest / bench / accuracy / dashboard / live-check / reset-kill
tests/         pytest suite (config, model, engine, risk, glm, tuner, bench, dashboard, cli)
  regression.py one-command regression gate (pytest + floors + golden)
  cli.py       run / backtest / bench / regression / accuracy / live-check / reset-kill
tests/         pytest suite (config, model, engine, risk, glm, tuner, bench, cli)
```

## Development

```bash
pytest                  # full suite
pytest tests/test_model.py -q
coverage run -m pytest && coverage report
scripts/regression.sh   # full regression gate (pytest + bench + regime-shift)
```

CI runs the full test matrix plus a regression-gate job on every PR (see `.github/workflows/ci.yml`).

## Operating PCBP (production notes)

**Where state lives.** Everything the bot remembers is under `data_dir` (default `data/`): `journal.jsonl` (append-only event log — trades, vetoes, bad bars, GLM events; not every bar), `window_<SYMBOL>.json` (rolling price windows, capped at 600 bars), `models/` checkpoints, and `risk_state.json` (kill-switch latch). Nothing else writes to disk; `data/` is git-ignored, so back it up if you care about learned state. Deleting `data/` = cold restart; the bot re-learns from scratch.

**Watch the kill switch.** A 20% drawdown latches the kill switch: the bot stops trading (learning continues) until a human runs `pcbp reset-kill`. If a long-running bot goes quiet, check `pcbp dashboard` — the badge is front and centre — or `data/risk_state.json`.

**Long runs.** `pcbp run --loop` persists memory continuously and exits cleanly on Ctrl-C, resuming where it left off. Journal growth is bounded by trade/veto event rate, not bar count. Model checkpoints and rolling windows are atomic writes — a crash mid-write never corrupts prior memory.

**Secrets.** Only ever in `.env` (loaded automatically from the directory you run `pcbp` from) or real environment variables; environment variables win. Never in config files, never committed. Live trading additionally requires all four interlocks (see above).

## Docker / Portainer (production deployment)

PCBP ships as one hardened container (bot loop + dashboard, supervised by an
entrypoint that forwards SIGTERM cleanly). It runs on a private Docker network
called `bots`, shared with CPTB and the Predictions Bot, with no reverse proxy
of its own:

- **All three bots in one stack (recommended)** — the combined stack in
  [XS-T/Predictions-Bot](https://github.com/XS-T/Predictions-Bot). The
  Predictions Bot is the hub and the only container on Traefik; it serves this
  dashboard at `https://<hub domain>/pcbp/` behind its login, and copies an
  existing `pcbp_data` volume across once without touching the original.
- **A — `docker-compose.yml`** (repo on host, builds locally),
- **B — `portainer/stack.yml`** (Portainer, prebuilt image).

```bash
cp .env.example .env        # add Alpaca paper keys (optional: empty = offline simulator)
docker compose up -d --build
```

**Control API** (optional, off by default): `PCBP_API_PORT` + `PCBP_API_TOKEN`
start a token-protected JSON API in the bot loop that the Predictions Bot hub
uses to show and control PCBP (pause/resume trading while it keeps learning,
kill switch, close positions, bounded overrides). See
[docs/deploy-docker.md](docs/deploy-docker.md#control-api-used-by-the-predictions-bot-hub).

Key properties: image is multi-stage, non-root, read-only rootfs, `cap_drop: ALL`,
`no-new-privileges`; only the `pcbp_data` volume is writable; container
`HEALTHCHECK` probes `/healthz`; `docker stop` gets a clean SIGTERM drain that
persists learned memory. Both variants share the fixed-name volume `pcbp_data`,
so you can move between CLI compose, Portainer and the combined stack without
cold-restarting the bot.

> ⚠️ **Dashboard exposure.** The dashboard has **no built-in auth** and binds
> loopback-only on bare metal. In a container it must bind `0.0.0.0`, so both
> variants publish it on the host's `127.0.0.1` only (SSH tunnel), and the
> combined stack serves it only behind the hub's login. Never publish the
> container port on `0.0.0.0`.

Full guides — including migrating an existing bare-metal `data/` into the
volume, backups, custom config under Portainer CE, and per-variant env
reference — are in **[docs/deploy-docker.md](docs/deploy-docker.md)**.

**What "production-ready" means here.** Paper-first by design, honest accuracy reporting against the 95% north-star, fee-aware trade gating, CI-enforced regression thresholds on learning quality, and a security-audited codebase ([NEX-69](https://github.com/XS-T/PCBP/pull/6): all 10 findings closed). The remaining known gap is live-feed wiring — the Alpaca client is implemented and interlocked but needs board-provided paper keys to exercise the real feed.

## Regression gate (lock behavior in CI)

The pytest suite pins mechanics; the regression gate additionally pins the
bot's **learned behavior** — accuracy floors and a golden-state baseline —
so a change that keeps every unit test green but quietly shifts what the
bot actually does still fails CI.

One command, stages in order, exit code = pass/fail:

```bash
scripts/regression.sh          # or: pcbp regression    (same thing)
pcbp regression --skip-pytest  # bench + regime-shift gates only
```

| Stage | What it checks | Floor |
|---|---|---|
| 1. pytest | full test suite | all green |
| 2. bench gate | 3 seeds × 2000 bars (isolated cold starts) | mean > 52% AND every seed > 50% |
| 3. regime-shift gate | seed 7, calm→violent market flip (1000+1000 bars) | post-shift accuracy > 50% |
| 4. golden-state | seeded runs vs committed baseline `tests/golden_baseline.json` | within ±1.0pp |

Everything uses temp dirs — the repo's `data/` (live bot memory) is never
touched. Measured total runtime: **~1–2 min** (pytest ~40s, bench ~2.3s,
shift ~0.8s); the CI job is hard-capped at 12 min.

**Threshold provenance** (measured 2026-11-01, Python 3.13.5 / numpy 2.5.4;
three consecutive runs bit-identical — the harness is deterministic):

- bench (seeds 11,22,33 × 2000 bars): mean **60.12%**, stdev 1.40pp,
  per-seed 61.55 / 60.07 / 58.75 → floors 52% / 50% sit ≥ 8pp below
  measured
- regime-shift (seed 7): post-shift **64.60%** → floor 50% sits 14.6pp
  below measured

`tests/test_regression.py` re-verifies these margins on every run
(measured ≥ floor + 2pp), so thresholds can never silently drift above
the measured distribution.

### When the gate fails

1. **pytest stage** — a real test regression; fix the code, not the test.
2. **bench / regime-shift floor** — accuracy dropped below a floor that
   measured ≥ 8pp margin. Something changed learning behavior: feature
   engineering, learning-rate/self-tune logic, trade gating. Bisect with
   `pcbp bench --bars 2000 --seeds 11,22,33` and `pcbp bench --shift-only`.
3. **golden-state** — behavior moved by ≥ 1pp from the committed baseline.
   If the change is **intentional** (an accepted model/feature change),
   regenerate and review the diff:
   ```bash
   pytest tests/test_golden.py::regenerate_golden_baseline
   git diff tests/golden_baseline.json   # explain the move in the PR
   ```
   If it is **not** intentional, treat it as a regression and bisect.
   The strict comparison runs pinned to Python 3.13 (where the baseline
   was measured) to avoid cross-version float-summation drift;
   `PCBP_GOLDEN=1` forces it on, `0` off.

Golden-state notes: accuracy tolerance is ±1.0 percentage point; trade
counts carry ±3 (integer counts can wobble a bar or two across BLAS
builds). Regeneration is always a deliberate, reviewed act — never commit
a regenerated baseline just to make CI green.

## Status

- [x] Online self-learning model with persistence
- [x] Paper broker simulator + Alpaca paper client
- [x] Risk gates + drawdown kill-switch
- [x] Live-mode interlocks
- [x] GLM-5.3 assist (optional, clamped)
- [x] Seeded reproducible backtests + pytest suite
- [ ] Alpaca live data feed wiring (client implemented; needs board keys to exercise real feed)
- [x] Security audit + regression test handoff
- [x] Frontend dashboard (local, read-only, loopback)
- [x] Production readiness pass (this release: v0.2.0 — packaging honesty, clean first-run UX, ops docs)
- [x] Docker / Portainer packaging (compose + Portainer stack on the shared `bots` network, hardened image, GHCR publish)

**Not financial advice. Paper-first by design. Use at your own risk.**
