# PCBP: Predictive Crypto Bot Platform

A self-learning Python crypto trading bot for Alpaca. It trades on **1-minute bars**, predicts 5 minutes ahead with an **online neural network** that learns from every bar, and **starts in paper trading and stays there until you deliberately unlock live mode**, with hard, layered interlocks.

PCBP is one of three bots:

| Bot | Repo | Trades on | Model |
|---|---|---|---|
| **PCBP** (this one) | XS-T/PCBP | 1-minute bars, 5-minute horizon | Online neural network |
| **CPTB** | [XS-T/CPTB](https://github.com/XS-T/CPTB) | 4h candles, 1-day horizon | Neural network + gradient-boosted trees |
| **Predictions Bot** | [XS-T/Predictions-Bot](https://github.com/XS-T/Predictions-Bot) | 1h candles, 1-day horizon | The master: learns from its own data and from CPTB and PCBP |

Each bot has its own Alpaca account and learns on its own. PCBP is also a **teacher** for the Predictions Bot, which reads its model files and journal read-only and rebuilds its predictions exactly.

**Two ways to run it:**
- **In the combined stack (recommended).** One Docker stack runs all three bots. PCBP runs as the trading loop only (`PCBP_ROLE=bot`) with a token-protected control API, and the Predictions Bot's central dashboard is its only dashboard.
- **On its own,** from the command line or as its own container, with the local read-only dashboard.

> **Honest note on the 95% target:** no model can predict crypto prices with 95% directional accuracy on arbitrary markets; that would be a money printer. PCBP treats 95% as a *north-star gauge*: the bot measures its own rolling directional accuracy against the target, reports the gap honestly, and self-tunes (learning rate, regularisation, confidence threshold) to close it. On learnable synthetic regimes it can genuinely reach high accuracy; on real crypto noise it reports what it actually achieves.

## What it does

- **Self-learning, with or without AI.** An online neural network learns from every bar: no GPU, no retraining jobs, no AI key required. Learning never stops.
- **Predictions first, then trading.** A coin can't buy until its model's predictions have proven accurate. Until then it keeps predicting and learning.
- **It learns from its trades too.** Every closed position becomes a lesson, labelled by its real result after fees.
- **It sees every candle size.** Alongside its own 1-minute bars, each prediction gets the market on 5m, 15m, 1h, 4h and 1d candles.
- **It remembers.** Model weights, normalisation state, per-coin bar windows, pending predictions, open trades and a journal persist to disk (`data/`); restart the bot and it continues where it left off.
- **Alpaca paper-first.** Default mode is paper. Live mode requires four interlocks simultaneously (config + env + CLI flag + signed acknowledgement file). Anything missing → silent fallback to paper with a logged reason.
- **Risk gates on every order.** Position-size caps, max open positions, minimum equity, confidence threshold and a drawdown kill switch that latches until a human resets it.
- **Optional Z.AI GLM-5.3 assist.** When enabled and keyed, GLM-5.3 reviews aggregate performance stats and proposes *bounded* hyperparameter tweaks. The bot's learning never depends on it.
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

1. Create a free account at [app.alpaca.markets](https://app.alpaca.markets) and open a **Paper** account. If you also run the other bots, give PCBP **its own paper account** (open another from the account menu): bots that share an account see, and may sell, each other's coins.
2. Copy `.env.example` to `.env` and paste your paper API key and secret (`ALPACA_API_KEY_ID` / `ALPACA_API_SECRET_KEY`).
3. Run:

```bash
pcbp run --loop
```

The bot uses the paper endpoint (`https://paper-api.alpaca.markets`) by default. No live endpoint is ever contacted unless every interlock passes. At start it also fills the slower candle sizes from Alpaca's history, so 1h, 4h and 1d don't need days to warm up.

**Expect no trades for the first day or so.** Each coin needs 1,000 graded predictions (about 17 hours of 1-minute bars) with 53%+ recent accuracy before it can buy.

## The model: an online neural network

Each coin has its own model, and it learns from every prediction the moment the real outcome is known:

```
prediction = w·x + b  +  y_scale × network(z)
    x = the 12 features from PCBP's own 1-minute bars, standardised on the fly
    z = those 12 + 40 from the multi-timeframe view (52 inputs)
    network = 52 → 16 → 8 tanh units
```

- **Linear skip path:** the `w·x + b` part is exactly the original linear model, trained the same way, with the same self-tuning. It only sees the 12 base features.
- **The network** learns what a straight line can't: curves and interactions, like momentum that only matters when volatility is low, or a 1-minute move that only matters when the daily trend agrees.
  - **Units:** it works in units of a typical move (`y_scale`), since raw 1-minute returns are too small to learn from.
  - **Training:** RMSprop steps, with its own light regularisation (`nn_l2`), separate from the self-tuner's.
  - **Unlearning:** in a hostile stretch, the self-tuner shrinks its output layer to unlearn.
- **Safety:** errors are clipped, non-finite inputs are skipped, every weight matrix is bounded, and NaN or wrong-shape checkpoints are rejected.

Settings (`config.yaml`): `model_type: neural | linear` and `nn_hidden: [16, 8]` (up to 4 layers of 1–256 units).

### It sees every candle size

Alongside the 12 features from its own 1-minute bars, each prediction gets the same market on **5m, 15m, 1h, 4h and 1d** candles (`pcbp/mtf.py`):
- **What's measured:** for each size, momentum over 1, 4 and 16 candles, volatility, RSI, distance from the 20-candle average, position in the 20-candle range, and unusual volume. That's 40 more inputs.
- **Where the candles come from:** they're built from PCBP's own bars as they arrive. When online, the slow sizes are filled from Alpaca at start.
- **No peeking:** only candles that had fully closed count, and a size with stale data gives no opinion.
- **The network uses them, the linear part doesn't:** fed to the linear part too, they added noise and cost accuracy (55.1% in testing).
- **Setting:** `multi_timeframe: true`.

### Predictions first, then trading

A coin can't buy until its model's predictions have proven accurate:
- at least 1,000 graded predictions (about 17 hours of 1-minute bars);
- 53%+ direction accuracy on recent ones;
- above 50% overall.

Until then it keeps predicting and learning but places no buys. **Selling a position it already holds is always allowed.** Each coin unlocks on its own, and the journal records every lock and unlock (the hub also alerts on them). Settings: `lock_trading_until_proven`, `unlock_min_outcomes`, `unlock_min_accuracy`.

### It learns from its trades

When a position closes (on a sell signal, or closed from the hub), the model gets a lesson: what it saw when it bought, labelled with the real round-trip result after fees on both sides.
- **Weight:** 3× a normal outcome, because it's a real result (`trade_lesson_weight`).
- **Kept apart:** lessons don't touch the prediction track record, so they can't inflate the accuracy that unlocks trading.
- **Survives restarts:** an open position's entry is saved, so it still teaches after a restart.
- **Turning it off:** `learn_from_trades: false`.

### Measured on PCBP's benchmark

3 seeds × 2,000 bars of seeded synthetic markets, direction accuracy:

| Version | Mean | After a regime shift |
|---|---|---|
| Linear model (original) | 60.1% | 64.6% |
| Online neural network | 61.2% | 65.2% |
| + trading lockout and trade lessons | 61.3% | 63.8% |
| **+ multi-timeframe view (current)** | **68.7%** | **70.4%** |

On a curved pattern a straight line can't see, the network scores 87% vs 47% (`tests/test_neural.py`). The lockout means fewer, later trades (8/9/0 per seed vs 23/27/9), because buying waits for proof. These are synthetic markets; on real crypto, expect much less.

### Existing models migrate automatically, with a backup

On start, every older checkpoint is upgraded in place, and the original is first copied untouched to `data/models/backup/` (never overwritten, file permissions kept):

| From | Backup name | What happens |
|---|---|---|
| Linear model | `model_<coin>.linear-before-neural.<time>.json` | Weights, standardisation, learning rate, regularisation and full track record carry over. The network's output starts at zero, so **the migrated model predicts exactly what the old one did**, then learns more from there. |
| 12-input neural model | `model_<coin>.12-inputs-before-52.<time>.json` | Gains the 40 multi-timeframe inputs at zero weight, so it predicts exactly as before and learns to use them from there. |

Each migration is saved straight away and journaled (`model_migrated`).

**Going back:** set `model_type: linear` in `config.yaml`. The neural checkpoint is backed up the same way, and its linear path becomes the linear model. You can also copy a backup file back over `model_<coin>.json` with the bot stopped.

## Going live (deliberate, four-step interlock)

Live trading is possible but intentionally hard:

1. `config.yaml`: set `trading_mode: live`
2. Environment: `export PCBP_ALLOW_LIVE=yes`
3. CLI: add `--i-understand-live-risk`
4. Create the acknowledgement file:
   ```bash
   mkdir -p data && printf 'I ACCEPT LIVE TRADING RISK' > data/LIVE_RISK_ACKNOWLEDGED
   ```

Missing any one → the bot runs paper and tells you why (`pcbp live-check` shows status). Each coin's trading lockout still applies in live mode. Live trading can lose real money; the interlocks exist so it can only ever happen on purpose.

## Local web dashboard (standalone)

```bash
pcbp dashboard                 # http://127.0.0.1:8501, loopback only by default
pcbp dashboard --port 8600 --refresh 5 --open-browser
```

A zero-dependency (stdlib `http.server`) read-only window into the bot's brain while it runs or after it stops. It renders **persisted memory only**: model checkpoints (accuracy, learning rate, learning curve vs the 95% target and the 50% coin-flip line), price sparklines from the rolling windows, the journal tail (trades, vetoes, GLM events), and the kill-switch latch state. It never changes state, never places orders, and serves **only `/`**: probing `/config.yaml` or `/data/...` returns 404. Non-loopback binds print an explicit warning.

In the combined stack this dashboard isn't run; the hub's PCBP page shows the same data plus the controls.

## Control API (used by the Predictions Bot hub)

Off unless both `PCBP_API_PORT` and `PCBP_API_TOKEN` are set. It runs inside the bot loop, and every request except `GET /healthz` needs `X-Internal-Token: <token>`:
- **Reads** live engine state: `/api/status`, `/api/validate` (is trading and learning actually working: fresh bars, models learning, accuracy above a coin flip, the per-coin trade gate, broker, kill switch), and the views behind the hub's PCBP tabs: `/api/trades` (round trips rebuilt from the whole journal, older history included), `/api/predictions` (graded predictions and hit rates), `/api/learning` (each model's architecture, migration, unlock progress, backups), `/api/checks` (vetoes, locks, hub changes, errors), `/api/equity`, and `/api/journal` (filter with `type=` and `q=`).
- **Changes only bounded things:** `/api/control/pause` (keeps predicting and learning, places no orders), `/kill` (the same persisted latch the drawdown guard uses), `/close`, `/overrides`, and `/api/settings`: 15 trading, trade-gate, predictions-first and learning settings, each within a safe range, applied on the next bar and kept across restarts (null = back to config.yaml). Settings that reshape the models or the feed (coins, candle size, horizon, model type, network layers, multi-timeframe) stay in config.yaml.

Every change is journaled with the hub user who made it. State lives in `<data_dir>/control.json`. Never publish this port. Details: [docs/deploy-docker.md](docs/deploy-docker.md#control-api-used-by-the-predictions-bot-hub).

## Z.AI GLM-5.3 assist (optional)

```yaml
glm:
  enabled: true
  api_key_env: ZAI_API_KEY   # export ZAI_API_KEY=sk-...
  model: glm-5.3
```

GLM receives only aggregate performance statistics, never keys or credentials. Its advice is JSON with hard clamps (`lr multiplier 0.5–2.0`, `l2 1e-6–1e-1`, `confidence threshold 5e-4–1e-2`); anything outside range or unparseable is discarded. Without a key the bot keeps learning exactly the same way.

## Architecture

```
pcbp/
  config.py     layered config + live interlocks
  features.py   scale-free feature engineering (12 base features)
  mtf.py        multi-timeframe view: 40 inputs from 5m-1d candles, no lookahead
  model.py      online linear learner + self-tuning + persistence; trade lessons
  neural.py     online neural network (default): linear skip path + 16-8 tanh network; migrations
  memory.py     journal, rolling windows, pending predictions, open trades, checkpoints, backups
  engine.py     decision loop: predict → trade gate → risk gate → execute → learn
  risk.py       position caps, drawdown kill switch
  control.py    token-protected control API for the Predictions Bot hub
  views.py      read-only views for the hub's dashboard (round trips, prediction stats, model detail, checks)
  paper.py      offline paper broker simulator
  alpaca.py     Alpaca REST client (paper default): orders, positions, bars
  glm.py        optional GLM-5.3 assist client with clamped advice
  tuner.py      GLM live tuning loop (backoff, never blocks learning)
  synth.py      seeded synthetic markets for reproducible tests
  bench.py      multi-seed benchmark + regime-shift stress harness
  regression.py one-command regression gate (pytest + floors + golden)
  dashboard.py  local read-only web dashboard (stdlib, loopback default)
  cli.py        run / backtest / bench / regression / accuracy / dashboard / live-check / reset-kill
tests/          pytest suite (config, model, neural, mtf, trade learning, engine, loop, fee gate,
                alpaca, control, security, glm, tuner, bench, dashboard, cli, regression, golden)
```

## Development

```bash
pytest                  # full suite
pytest tests/test_model.py -q
coverage run -m pytest && coverage report
scripts/regression.sh   # full regression gate (pytest + bench + regime-shift)
```

CI (`.github/workflows/ci.yml`) runs the full test matrix plus the regression gate on every pull request. The image workflow (`docker-publish.yml`) waits for packaging validation and the tests, builds and smoke-tests the image on pull requests without publishing, and publishes `ghcr.io/xs-t/pcbp:latest` from `main`.

## Operating PCBP (production notes)

**Where state lives.** Everything the bot remembers is under `data_dir` (default `data/`):

| File | What it holds |
|---|---|
| `journal.jsonl` | Append-only event log: trades, vetoes, bad bars, locks and unlocks, migrations, control actions, GLM events (not every bar) |
| `window_<COIN>.json` | Rolling 1-minute price window (capped at 600 bars) |
| `pending_<COIN>.json` | Predictions waiting for their 5-minute outcome |
| `mtf_<COIN>.json` | The multi-timeframe candle state |
| `open_trade_<COIN>.json` | An open position's entry, so it can teach after a restart |
| `models/model_<COIN>.json` | Model checkpoints; `models/backup/` keeps every pre-migration copy |
| `risk_state.json` | Kill-switch latch |
| `control.json` | Pause state and settings changed from the hub |
| `predictions_<COIN>.jsonl` | Every graded prediction (predicted, actual, right or wrong, what the bot did), for the dashboard; keeps the newest half once past 8 MB |
| `equity.jsonl` | Account equity every 5 minutes, for the dashboard |

Nothing else writes to disk. `data/` is git-ignored, so back it up if you care about learned state. Deleting `data/` means a cold restart: the bot re-learns from scratch and has to prove its predictions again before trading.

**Watch the kill switch.** A 20% drawdown latches the kill switch: the bot stops trading (learning continues) until a human runs `pcbp reset-kill` or resets it from the hub. If a long-running bot goes quiet, check the dashboard (the badge is front and centre), the hub, or `data/risk_state.json`.

**Long runs.** `pcbp run --loop` persists memory continuously and exits cleanly on Ctrl-C, resuming where it left off. Journal growth is bounded by trade/veto event rate, not bar count. Checkpoints and windows are atomic writes, so a crash mid-write never corrupts prior memory.

**Secrets.** Only ever in `.env` (loaded automatically from the directory you run `pcbp` from) or real environment variables; environment variables win. Never in config files, never committed.

## Docker / Portainer

PCBP ships as one hardened container (bot loop + dashboard, supervised by an entrypoint that forwards SIGTERM cleanly). It joins a private Docker network called `bots`, with no reverse proxy of its own:

- **All three bots in one stack (recommended):** the combined stack in [XS-T/Predictions-Bot](https://github.com/XS-T/Predictions-Bot). PCBP runs headless there (`PCBP_ROLE=bot` + the control API), the hub is its only dashboard, and an existing `pcbp_data` volume is copied across once without touching the original.
- **A: `docker-compose.yml`** (repo on host, builds locally).
- **B: `portainer/stack.yml`** (Portainer, prebuilt image).

```bash
cp .env.example .env        # add Alpaca paper keys (optional: empty = offline simulator)
docker compose up -d --build
```

Key properties: multi-stage, non-root, read-only root filesystem, `cap_drop: ALL`, `no-new-privileges`; only the data volume is writable; a `HEALTHCHECK` probes `/healthz`; `docker stop` gets a clean SIGTERM drain that persists learned memory. Variants A and B share the fixed-name volume `pcbp_data`, so you can move between them without cold-restarting the bot.

> ⚠️ **Dashboard exposure.** The standalone dashboard has **no built-in auth** and binds loopback-only on bare metal. In a container it must bind `0.0.0.0`, so both variants publish it on the host's `127.0.0.1` only (reach it with an SSH tunnel). Never publish the container port on `0.0.0.0`. For access from outside, use the combined stack, where only the hub is exposed, behind Traefik with 2FA.

Full guides, including migrating an existing bare-metal `data/` into the volume, backups, custom config under Portainer CE and per-variant settings: **[docs/deploy-docker.md](docs/deploy-docker.md)**.

## Regression gate (lock behaviour in CI)

The pytest suite pins mechanics; the regression gate additionally pins the bot's **learned behaviour** (accuracy floors and a golden-state baseline), so a change that keeps every unit test green but quietly shifts what the bot actually does still fails CI.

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

Everything uses temp dirs; the repo's `data/` (live bot memory) is never touched. The CI job is hard-capped at 12 minutes.

**Where the floors sit** (current model, seeded and deterministic):
- bench (seeds 11, 22, 33 × 2000 bars): mean **68.65%**, per-seed 66.99 / 69.53 / 69.43, so the 52% / 50% floors sit 14+ points below measured;
- regime shift (seed 7): post-shift **70.40%**, 20 points above the 50% floor.

The floors were set when the linear model measured 60.12% / 64.60% and haven't been raised; `tests/test_regression.py` re-verifies on every run that measured accuracy stays at least 2 points above each floor.

### When the gate fails

1. **pytest stage:** a real test regression; fix the code, not the test.
2. **bench / regime-shift floor:** accuracy dropped below a floor with a wide margin. Something changed learning behaviour: feature engineering, learning-rate or self-tune logic, the network, trade gating. Bisect with `pcbp bench --bars 2000 --seeds 11,22,33` and `pcbp bench --shift-only`.
3. **golden-state:** behaviour moved by ≥ 1pp from the committed baseline. If the change is **intentional** (an accepted model or feature change), regenerate and review the diff:
   ```bash
   pytest tests/test_golden.py::regenerate_golden_baseline
   git diff tests/golden_baseline.json   # explain the move in the PR
   ```
   If it is **not** intentional, treat it as a regression and bisect. The strict comparison runs pinned to Python 3.13 (where the baseline was measured) to avoid cross-version float drift; `PCBP_GOLDEN=1` forces it on, `0` off.

Golden-state tolerance is ±1.0 percentage point on accuracy and ±3 on trade counts (integer counts can wobble a bar or two across BLAS builds). Regeneration is always a deliberate, reviewed act: never commit a regenerated baseline just to make CI green.

## Status

- [x] Online self-learning model with persistence
- [x] Online neural network (default), with automatic, backed-up migration of older models
- [x] Multi-timeframe view (5m–1d) feeding the network
- [x] Learning from closed trades
- [x] Per-coin trading lockout until predictions prove accurate
- [x] Paper broker simulator + Alpaca paper client (orders, positions, bars over REST)
- [x] Risk gates + drawdown kill switch
- [x] Live-mode interlocks
- [x] GLM-5.3 assist (optional, clamped)
- [x] Seeded reproducible backtests + pytest suite + regression gate
- [x] Local read-only dashboard
- [x] Control API for the Predictions Bot hub
- [x] Docker / Portainer packaging (hardened image, GHCR publish after tests)
- [ ] Verified against a real Alpaca account (the client is implemented and interlocked, but testing so far has been offline)

**Not financial advice. Paper-first by design. Use at your own risk.**
