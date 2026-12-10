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
  dashboard.py  local read-only web dashboard (stdlib, loopback default)
  dashboard.py local read-only web dashboard (stdlib, loopback default)
  cli.py       run / backtest / bench / accuracy / dashboard / live-check / reset-kill
tests/         pytest suite (config, model, engine, risk, glm, tuner, bench, dashboard, cli)
  regression.py one-command regression gate (pytest + floors + golden)
  cli.py        run / backtest / bench / regression / dashboard / accuracy / live-check / reset-kill
tests/         pytest suite (config, model, engine, risk, glm, tuner, bench, dashboard, regression, cli)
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
```

CI runs the full test matrix plus a regression-gate job on every PR (see `.github/workflows/ci.yml`).

## Operating PCBP (production notes)

**Where state lives.** Everything the bot remembers is under `data_dir` (default `data/`): `journal.jsonl` (append-only event log — trades, vetoes, bad bars, GLM events; not every bar), `window_<SYMBOL>.json` (rolling price windows, capped at 600 bars), `models/` checkpoints, and `risk_state.json` (kill-switch latch). Nothing else writes to disk; `data/` is git-ignored, so back it up if you care about learned state. Deleting `data/` = cold restart; the bot re-learns from scratch.

**Watch the kill switch.** A 20% drawdown latches the kill switch: the bot stops trading (learning continues) until a human runs `pcbp reset-kill`. If a long-running bot goes quiet, check `pcbp dashboard` — the badge is front and centre — or `data/risk_state.json`.

**Long runs.** `pcbp run --loop` persists memory continuously and exits cleanly on Ctrl-C, resuming where it left off. Journal growth is bounded by trade/veto event rate, not bar count. Model checkpoints and rolling windows are atomic writes — a crash mid-write never corrupts prior memory.

**Secrets.** Only ever in `.env` (loaded automatically from the directory you run `pcbp` from) or real environment variables; environment variables win. Never in config files, never committed. Live trading additionally requires all four interlocks (see above).

## Docker / Portainer / Traefik (production deployment)

PCBP ships as one hardened container (bot loop + dashboard, supervised by an
entrypoint that forwards SIGTERM cleanly) with three deployment variants:

- **A — `docker-compose.yml`** (repo on host, builds locally, Traefik v3 in-stack with Let's Encrypt TLS-challenge),
- **B — `portainer/stack.yml`** (fresh host via Portainer, prebuilt image, own Traefik),
- **C — `portainer/stack-existing-traefik.yml`** (your already-running Traefik via `TRAEFIK_NETWORK`/`TRAEFIK_ENTRYPOINT`/`TRAEFIK_CERTRESOLVER`).

```bash
cp .env.example .env        # set DOMAIN, ACME_EMAIL, DASHBOARD_USERS
docker compose up -d --build
```

Key properties: image is multi-stage, non-root, read-only rootfs, `cap_drop: ALL`,
`no-new-privileges`; only the `pcbp_data` volume is writable; container
`HEALTHCHECK` and Traefik both probe `/healthz`; `docker stop` gets a clean
SIGTERM drain that persists learned memory. All three variants share the
fixed-name volumes `pcbp_data` / `pcbp_letsencrypt`, so you can move between
CLI compose and Portainer without cold-restarting the bot.

> ⚠️ **Dashboard exposure.** The dashboard has **no built-in auth** and binds
> loopback-only on bare metal. In a container it must bind `0.0.0.0`, so the
> packaging publishes it *only* through Traefik + TLS + the mandatory
> `dash-auth` basic-auth middleware — never expose the container port
> directly, and never deploy without `DASHBOARD_USERS` set.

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
- [x] Docker / Portainer / Traefik packaging (compose + 2 Portainer stacks, hardened image, GHCR publish)

**Not financial advice. Paper-first by design. Use at your own risk.**
