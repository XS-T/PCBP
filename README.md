# PCBP

A self-learning crypto trading bot for **Alpaca**, and the senior of the three bots: its history goes back to October 2026. It trades spot crypto on 4-hour candles, predicts a day ahead, and learns from price history, from how its own predictions turned out, and from its own trades.

| Bot | Repo | Trades on | Model |
|---|---|---|---|
| **PCBP** (this one) | XS-T/PCBP | 4h candles, 1-day horizon | Neural network + gradient-boosted trees |
| **CPTB** | [XS-T/CPTB](https://github.com/XS-T/CPTB) | 4h candles, 1-day horizon | Neural network + gradient-boosted trees |
| **Predictions Bot** | [XS-T/Predictions-Bot](https://github.com/XS-T/Predictions-Bot) | 1h candles, 1-day horizon | The master: learns from its own data and from PCBP and CPTB |

PCBP and CPTB run the same trading and learning engine, each with its **own repo, image (`ghcr.io/xs-t/pcbp`), data, Alpaca account and settings**, so they can be changed separately. Both are **teachers** for the Predictions Bot, which reads their predictions, track records and closed trades.

**Its data:** `bot.db` (every candle, prediction, graded result, trade and setting) and `models/model_<number>.joblib`, kept in its Docker volume. Upgrades add any missing database columns and keep every row; older models keep predicting on the inputs they were trained on.

**The earlier 1-minute PCBP program** (online linear/neural model, `.json` model files) is kept on the [`legacy-1min-program`](https://github.com/XS-T/PCBP/tree/legacy-1min-program) branch. It isn't part of the stack any more; its files left in a data volume are moved aside by the stack's migrate step.

**Two ways to run it:**
- **In the combined stack (recommended).** One Docker stack runs all three bots. PCBP runs headless: no pages, no login and no published ports. You control it from the Predictions Bot's central dashboard. See [Managed by the Predictions Bot hub](#managed-by-the-predictions-bot-hub).
- **On its own,** with its own password-protected dashboard (Windows `run.bat`, or the Portainer stacks in `deploy/`).

> **Read this first.** Most trading bots lose money, mainly to fees. Alpaca's base crypto fee is 0.25% per side (taker), so every round trip costs about 0.5% plus spread before the bot makes a cent. The bot only counts a "win" when a move beats your account's actual fee and spread, it **buys nothing until its predictions have proven accurate**, and it **refuses to go live** until its current model shows an after-fee edge on data it never trained on.
>
> Paper trade for weeks, not days, and only go live with money you can lose.

The bot starts on Alpaca's **paper-trading account**: a real Alpaca account with fake money, where orders go through the same API as live and fill against real-time quotes. Switching to live changes only the keys and host, not the code path.

---

## What it does every candle

At every 4h candle close (or 1h, if you change the timeframe), the bot:

1. **Pulls fresh market data** from Alpaca: hourly bars (it keeps every one Alpaca has and builds 4h and daily bars from them) and 1-minute bars (5m and 15m are built from those).
2. **Runs its reality checks** on the data (see [Reality checks](#reality-checks-hallucination-control)). If any fails, it abstains.
3. **Predicts**, for each coin, the probability that a trade bought now makes money after fees, spread and a small safety margin, within the horizon.
4. **Grades its old predictions** whose horizon has passed, as the trade it would really have taken. That's its report card.
5. **Trades** on Alpaca, once its predictions have proven accurate:
   - buys the strongest signals above the entry threshold, sized by confidence and capped by your spending limits;
   - sets an ATR-based stop loss and take profit, with an optional trailing stop;
   - exits early if a signal turns bearish, or at the horizon. If the signal is still bullish at that point, the trade is rolled forward instead.
6. **Learns** (next section).

## How it learns

| Loop | Learns from | What changes |
|---|---|---|
| **Market model** (neural network + trees) | Every hourly bar Alpaca has plus the newest candles, weighted toward recent data; the market on six candle sizes; its own closed trades once the gate below is open | Retrains every 24h. A new model only replaces the live one if it does at least as well on recent data neither trained on (champion vs challenger). |
| **Calibration** | Its own graded predictions | Maps "model says 70%" to what actually happened, so confidence stays honest. |
| **Threshold** | Graded predictions | Auto-tunes the entry threshold to whatever has actually been profitable after fees, and gets pickier when nothing is working. |
| **Trade meta-model** | Its own closed trades, once the gate is open | After 30+ trades, learns which kinds of setups lost money and vetoes or shrinks them. |
| **Fill quality** | Every Alpaca fill | Real slippage becomes the trading cost the market model trains with. |

### Predictions first: the gate and the trading lockout

Predictions have to prove themselves before anything else happens. Three checks must all pass:
- **Enough predictions graded:** 300 by default.
- **Real skill on unseen data:** the live model's AUC is 0.55 or more (0.5 is a coin flip).
- **Honest confidence:** on recent predictions, what it said matches what happened within 10 points, and its buy signals aren't overconfident. This is judged on every graded prediction, not just the buy signals, so a bot that rarely signals can't get stuck behind the gate.

Until they pass:
- **No buying at all**, paper or live (**No trading until predictions prove accurate**, on by default). It keeps predicting, grading and learning from price history, and stops, targets and exits still run on anything it already holds. Switching to live is refused.
- **No learning from trades** (**Predictions first, then trade data**, on by default). That covers trades as training examples and the losing-setups filter.

**Where to see it:** the status strip says "trading locked until predictions prove accurate", and the Learning tab's "Trade data in learning" line and the Checks tab show what it's still waiting for (for example "Graded predictions: 120 of 300"). Each lock and unlock goes to the log and to the hub's alerts.

If you turn the lockout off but keep the gate, the bot paper trades meanwhile and keeps every trade, so they all start teaching the moment the gate opens.

### The neural network

The market model is a blend of two models (Settings → **Model**: `ensemble`, the default, `neural` or `gbm`):

- **Neural network:** a feed-forward network (multi-layer perceptron) with two hidden layers of 32 and 16 ReLU units, trained with Adam and L2 weight decay. Inputs are median-filled, standardised and clipped at ±5σ.
- **Gradient-boosted trees:** the original model.

How it trains:
- The network trains one epoch at a time on the older part of history, and is checked after every epoch on a validation slice it never trains on.
- Training stops once validation loss hasn't improved for 20 epochs. It keeps the weights from its best epoch, which is the point before it starts memorising noise.
- The trees and the network are blended in whatever proportion gives the lowest validation loss.
- The blend is then scored on the most recent data neither model has seen. That score decides whether it replaces the live model.

**Learning tab graphs:** training vs validation loss per epoch and validation AUC per epoch (live while it trains, with a marker at the epoch it kept), and AUC on unseen data for the network, the trees and the blend for every model version.

It's scikit-learn's neural network (no PyTorch or GPU needed), so it installs the same on Windows, Docker and ARM boards.

### What the model sees: every candle size

Each prediction gets **78 inputs**:
- **30 from its own candles:** returns, volatility, RSI, MACD, distance from moving averages, volume, time of day, and BTC context.
- **48 from six candle sizes at once:** 1m, 5m, 15m, 1h, 4h and 1d. For each size: momentum over 1, 4 and 16 candles, volatility, RSI, distance from the 20-candle average, position in the 20-candle range, and unusual volume. They're named like `1d_r16` (the last 16 days' move) or `1m_vol16` (the last 16 minutes' volatility).

The bot keeps trading its own size (4h by default).

- **No peeking:** at a decision made when a candle closes, every size contributes only candles that had fully closed by then. A size with a data gap contributes nothing rather than old numbers. Tests check both.
- **1-minute history:** all of it is downloaded from Alpaca (Settings → **1-minute history**, 0 = everything, the default). The first download runs in the background, shown in the status strip, and resumes after a restart. Once it's complete the bot retrains once so the model sees every size. Expect roughly 150–250 MB per coin.
- **Existing models keep working:** a model remembers the inputs it was trained on, so models from before the multi-timeframe view keep predicting on their 30. A new model only replaces the live one if it scores better on unseen data.

### How predictions are graded (and what the model learns to predict)

A prediction isn't graded on "did the price go up". It's graded as **the trade the bot would really have taken**, simulated hour by hour on Alpaca's hourly candles:

1. **Entry:** the open of the next hour after the candle closes, plus the measured spread or slippage. Alpaca's fee is taken in coin.
2. **Stop loss:** `stop_atr_mult` × ATR below entry. It trails up behind the highest high so far if the trailing stop is on.
3. **Take profit:** `tp_atr_mult` × ATR above entry.
4. **Hour by hour:**
   - If the stop is hit, it sells there. If the price gaps below the stop, it sells at that hour's open, as a real market order would.
   - If the target is hit, it sells there.
   - If both happen in the same hour, it assumes the stop came first. That's conservative.
   - If neither happens, it sells at the close of the last hour in the horizon.
5. **Exit:** the sell price minus slippage, with the fee charged again.

**Win** means that trade made money after all of the above. The model trains on exactly the same simulation (with a small `min_edge` safety margin on top), so what it learns to predict is what gets graded and what it trades.

The Predictions tab shows each prediction's net result, how it exited (stop, target or horizon) and the raw price move for comparison.

### Prediction horizon: how far out

Settings → **Prediction horizon** sets how far ahead it predicts, which is also the longest it holds a trade: 1 hour to 7 days, in whole candles.

**The default is 1 day (24h) on 4-hour candles.** A round trip costs about 0.6% at Alpaca's base fee plus spread. Over 4 hours a typical crypto move is only about 1%, so costs eat roughly half of it. Over a day a typical move is several percent, so costs are a small slice, while predictions still get graded every day.

**The horizon check** (Settings) works it out from *your* Alpaca data. For each horizon it shows the typical move, the share eaten by costs, and how a trade at a random time would have done under the same rules. It recommends the shortest horizon where costs are at most a quarter of a typical move. **Use** switches to it and retrains.

### Training data

- **Price history:** every hourly bar Alpaca has for each coin (Settings → **History to learn from**, 0 = everything, the default). An install that started with a shorter history fetches the earlier bars backwards once.
- **Recency:** newer data counts more (Settings → **Recency half-life**, 180 days by default).
- **Its own closed trades** (once the gate is open): each one uses the market as the bot saw it when it bought, labelled by what really happened after Alpaca's fills and fees. Paper trades count 3×, live trades 6×.
- **Judging the model:** always only on market data it has never seen.

### Learning from its Alpaca trades

- **Every closed trade** feeds the trade meta-model once the gate is open. A trade counts as a win only if it made money after the fees Alpaca actually charged.
  - Sell fees post at end of day, so when they arrive the bot corrects the trade and re-learns.
  - Positions you close yourself on Alpaca are booked at Alpaca's fill price and learned from too.
  - Live trades count double for the meta-model, because they're real money and real fills.
  - A run of only losses is still a lesson: the model then rates similar setups at their actual (low) win rate and vetoes them.
  - On paper, about 1 in 5 vetoed setups still trades at half size, so the bot can find out whether it has improved instead of locking itself out.
- **Fill quality:** every fill is compared with the mid price at the moment the bot decided to trade. Once there are 10 or more fills, the median slippage (or the quoted spread, whichever is larger) becomes the slippage cost the market model trains with.

The Learning tab shows how many Alpaca trades it has learned from (paper / live) and the real fill slippage.

### Managing trained models

Every training run is a model version. The newest winner is **champion** (live); the ones it replaced are **retired** (kept on disk for rollback). Challengers that lost are **rejected**; they keep only their scores, no file.

The Learning tab's model history has these controls:
- **Use:** makes a retired model live again (a rollback). Only possible when it was trained for your current timeframe and horizon.
- **Delete:** removes one retired or rejected model, file included. The live model can't be deleted.
- **Delete retired models:** removes all retired and rejected models except the newest N, plus model files nothing points to (for example from an interrupted run).
- Settings → **Auto-delete old models** does the same after every training run, keeping the newest N.

Model files are found by name inside the current `data/models` folder, so moving the data folder (Windows to a Docker volume, or to another server) keeps every model working. Changing the Model setting yourself switches straight to the new type; otherwise an existing model stays live until a new one beats it on the same unseen-data test.

---

## Alpaca is the source of truth

The bot doesn't invent any numbers about your money. Everything comes from Alpaca through your API keys:

| What | Where it comes from |
|---|---|
| Capital, cash, buying power | `GET /v2/account`: whatever your Alpaca paper (or live) account holds |
| Equity curve | `GET /v2/account/portfolio/history` (24/7 continuous) |
| Positions and unrealized P&L | `GET /v2/positions`, re-synced every 30s. If you sell something yourself on Alpaca, the bot notices and follows. |
| Fills and prices | The order's `filled_qty` / `filled_avg_price` |
| Fee rate the model learns with | Your account's `crypto_tier`, mapped to Alpaca's published fee schedule (taker, since the bot uses market orders) |
| Fees actually charged | Buy fees: coins received vs coins filled. Sell fees: `CFEE` account activities, which Alpaca posts at end of day. |
| Slippage the model learns with | Median half bid/ask spread measured from Alpaca's live quotes, then real fill slippage |
| Daily loss check | Alpaca `equity` vs `last_equity` (previous close) |
| Which coins it can trade | `GET /v2/assets?asset_class=crypto`. Coins Alpaca doesn't list as tradable are removed or rejected. |
| Order history | `GET /v2/orders`, including orders you placed yourself |

Fee rate and slippage can't be typed in by hand. The only things you set are strategy choices: which coins, how confident it must be, position size as a fraction of your Alpaca equity, stops, and so on.

### How the Alpaca connection works (`app/alpaca_client.py`)

- **Hosts:** trading on `paper-api.alpaca.markets` (paper) or `api.alpaca.markets` (live); data on `data.alpaca.markets/v1beta3/crypto/us`. Auth uses the `APCA-API-KEY-ID` / `APCA-API-SECRET-KEY` headers.
- **Orders:** market orders with `qty` and `time_in_force=gtc`, rounded to the coin's `min_trade_increment` and checked against its `min_order_size`.
  - The bot polls each order until it's done. If it's still working after 30 seconds, the bot cancels it and keeps whatever filled.
  - If a sell only partly fills, the rest stays open and is retried on the next 30-second tick.
  - Every order has a unique client order ID. After a network error, the bot looks the order up instead of resubmitting.
- **Fees:** Alpaca takes crypto fees from the asset you receive: coins on a buy, USD on a sell. On buys the bot reads the position after the fill, so it knows exactly how many coins it got. Sell fees post at end of day as `CFEE` activities, matched to the trade hourly. If Alpaca never posts one (for example, if paper doesn't charge it), nothing is booked.
- **Positions:** looked up by the slash-less symbol (`BTCUSD`). If you hold the same coin yourself in that account, the bot only ever sells its own quantity. It's still cleanest to give the bot an account of its own.

---

## Safety

### Safety rails

- Starts in **paper mode** with trading **off**. You press *Start trading*.
- **No buying until predictions prove accurate** (see [the gate](#predictions-first-the-gate-and-the-trading-lockout)).
- **Account-sized.** Each position is at most *max position size* × your Alpaca equity, scaled down when the bot is less confident, never more than Alpaca's crypto buying power, and within your spending limits.
- **Your coins stay yours.** Positions you opened yourself are marked "you", and the bot never sells them. It only ever sells the quantity it bought.
- **Live mode** requires your password plus typing `GO LIVE` (in the hub: your password plus a 2FA code), a check that the Alpaca live account is ACTIVE with crypto enabled, the predictions gate passing, and no open bot positions. It starts **paused**.
- **No proven edge = no live trades.** Paper keeps trading so it can keep learning.
- **Daily loss kill switch** (default −5% vs Alpaca's previous-close equity) blocks new trades until you reset it. The manual kill switch can also sell everything.
- **Spot only:** no leverage or shorting, so nothing can be liquidated.

### Spending limits

Settings → **Spending limits** caps what the bot may spend, on top of Alpaca's own buying power. 0 means no limit.

| Limit | Default | What it caps |
|---|---|---|
| Total invested at once | $2,000 | All bot positions together, at cost |
| Per coin | $500 | Each coin, with per-coin overrides (e.g. BTC $1,000, DOGE $100) |
| Per trade | $500 | Any single buy |
| Per day | $2,000 | Total bought in any rolling 24 hours (selling doesn't reset it) |

A buy that would go over a limit is trimmed to fit. If less than $10 of room is left, it's skipped and logged on the Checks tab. Positions already above a limit aren't sold; the limits only block new buys.

### Reality checks: hallucination control

The bot has no language model. Here, "hallucinating" means acting confidently on something real data doesn't back up. Before every prediction it checks:

- **Data freshness:** the newest Alpaca candle is under 2h old, and at most 3 of the last 48 hours are missing.
- **Sane candles:** no move far beyond the coin's typical size, and the close sits inside the candle's own high/low.
- **Live agreement:** the live Alpaca quote is within 3% of the last candle.
- **Familiar market:** fewer than 3 features sit outside anything seen in training (each model stores its training ranges).
- **Model agreement:** the neural network and the trees are within 25 points of each other.

Any failure means the bot **abstains**: the prediction is recorded with the reason and graded later, so you can see whether abstaining was right. It's never traded on, and never used to calibrate confidence. Live quotes that are wildly off are ignored rather than triggering a stop, and orders are skipped when the price has run away from the prediction.

**Automatic correction:** if recent signals made money far less often than the bot said (at least 30 signals, actual more than 10 points below stated, z < −2), it recalibrates, raises the entry threshold, retrains, and pauses live entries until a retrained model passes the edge check. If many predictions are out of range, it retrains on the newest data.

**Your corrections (Checks tab):**
- **Flag** a prediction or **Exclude** a trade so it's never learned from.
- **Mark bad data:** pick a coin and a time range. It's re-downloaded from Alpaca, excluded from training and grading, and predictions that relied on it are excluded from learning.
- **Pause** a coin.
- **Retrain with corrections** applies everything.

All the check thresholds are in Settings.

### Coin picker: choosing coins from data

Settings → **Scan all Alpaca coins** scores every coin Alpaca lists as tradable (stablecoins skipped) on about a year of its data: days of history, the live spread, dollars traded per day, how much of a typical move costs eat, how random entries would have done, and most important, **the net result of the current model's own picks on that coin, graded as real trades on data it never trained on**.

A coin is **recommended** when it has 300+ days of history, a round-trip spread under 1%, at least 10 signals to judge, and the model's picks made money after costs. **Use these** switches to the top N; **Add** and **Remove** change one coin. Changing coins retrains the model. **Auto-pick coins weekly** does it automatically (off by default).

---

## Running it

### Alpaca keys (5 minutes, free)

1. Sign up at https://alpaca.markets. A paper account is created automatically. If you also run the other bots, open a **separate paper account for each bot** from the account menu: bots that share an account see, and may sell, each other's coins.
2. Make sure the account menu says **Paper**, then on the home page, under **API Keys**, click **Generate**. Copy the key and the secret; the secret is shown once.
3. Put them in `.env` (standalone) or the stack's environment variables (combined stack: `PCBP_ALPACA_KEY_ID` / `PCBP_ALPACA_SECRET`):
   ```
   ALPACA_PAPER_KEY=PK...
   ALPACA_PAPER_SECRET=...
   ```
   Paper keys also power the market data, so that's all you need to start.

### Check that Alpaca trading works (do this first)

Settings → **Run paper trade test**. On your Alpaca **paper** account it checks the account is active with crypto enabled, reads BTC/USD's trading rules, gets a live quote, buys about $15 of BTC, confirms the position grew, sells exactly what it bought, and confirms both orders appear in Alpaca's order history. Every step shows pass or fail with Alpaca's own numbers. The test trade isn't recorded as a bot trade, so it never affects what the bot learns.

### Windows (testing)

1. Install Python 3.11+ (tick "Add to PATH").
2. Double-click `run.bat`. The first run creates `.venv`, installs packages, creates `.env` and opens it.
3. Set `ADMIN_PASSWORD` and your Alpaca paper keys in `.env`, save, and run `run.bat` again.
4. The dashboard opens at http://127.0.0.1:8000. Go to Settings → **Test paper account**.

The first start downloads every hourly bar Alpaca has (a few minutes), trains the first model, then downloads 1-minute history in the background and retrains once that's done. Watch the status strip and the **Logs** tab.

**Upgrading:** replace the code and keep your `data` folder. The database adds any missing columns on start and keeps every row, and existing models keep working.

Manual alternative (e.g. from PyCharm):
```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env   (then edit it)
.venv\Scripts\python -m app.main
```

To try it with no keys at all, set `DATA_SOURCE=synthetic`. It runs on fake prices with a local simulator.

### Docker / Portainer

- **All three bots together (recommended):** the combined stack in [XS-T/Predictions-Bot](https://github.com/XS-T/Predictions-Bot) (`deploy/README.md` there). It runs this repo's image `ghcr.io/xs-t/crypto-bot:latest` headless and copies an existing PCBP volume across without touching the original.
- **PCBP on its own:** [deploy/README.md](deploy/README.md) has Portainer stacks with its own dashboard on a port and no Traefik.
- **Plain Docker Compose:** `cp .env.example .env`, edit it, then `docker compose up -d --build`. The dashboard is on `127.0.0.1:8000`; reach it with an SSH tunnel.

**The image** is built by `.github/workflows/docker-publish.yml`. It runs the tests first; pull requests then do a test build without publishing, and pushes to `master` publish `ghcr.io/xs-t/crypto-bot:latest` (amd64 + arm64).

### Managed by the Predictions Bot hub

In the combined stack, PCBP runs with `HEADLESS=true` and `INTERNAL_TOKEN=<secret>` (the hub's `PCBP_TOKEN`):
- **No pages or password login of its own.** Only the hub's server can call its API, with `X-Internal-Token`, and each action is logged under the hub user who made it (`hub:<name>`). Browsers never see the key.
- **Everything in this README is controlled from the hub's PCBP page:** start/pause, kill switch, close positions, settings, retrain, models, corrections and going live.
- **`GET /api/validate`** reports whether trading and learning are actually working: engine, Alpaca account, fresh data, model and retraining, unseen-data AUC, predictions being made and graded, confidence vs reality, the predictions gate, kill switch, and recent errors. The hub shows it on its overview and alerts when a check fails.
- **The Predictions Bot learns from PCBP** by reading its data volume read-only: its predictions and how they turned out, its champion model, and its closed trades.

### Going live

1. Paper trade until all of these are true:
   - the predictions gate has passed and the **Learning** tab shows the edge check passing;
   - the calibration chart hugs the diagonal;
   - paper P&L is positive *after fees* over 50–100+ closed trades, and beats simply holding BTC over the same period.
2. Open an Alpaca live account and fund it with only what you're fine losing. The bot sizes from that balance. Crypto has to be available in your state; **Test live account** will tell you.
3. Switch the Alpaca dashboard to **Live**, generate live API keys, add `ALPACA_LIVE_KEY` / `ALPACA_LIVE_SECRET` (combined stack: `PCBP_ALPACA_LIVE_KEY` / `PCBP_ALPACA_LIVE_SECRET`), and restart.
4. Close any paper positions. Then **Switch to LIVE…** → **Start trading**. Start with a small total spending limit.

---

## Dashboard (standalone only)

When PCBP runs on its own it has its own dashboard. In the combined stack the hub's PCBP page has the same tabs.

A status strip at the top shows what the bot is doing: downloading history (with a progress bar), training (stage and elapsed time), or **Ready** with the model version, whether trading is on or locked, the next candle, and the last training result. A pop-up appears when training finishes and whenever the bot buys or sells; **Enable desktop alerts** turns them into browser notifications.

- **Overview:** Alpaca account line (number, status, fee tier), equity and change since previous close, buying power, unrealized P&L, spending, the equity curve, live signals, and every Alpaca position, marked bot or you.
- **Trades:** round trips at Alpaca fill prices and fees, P&L by coin and exit reason, and Alpaca's order history.
- **Predictions:** every prediction, how it turned out, and flags.
- **Learning:** calibration chart, the learning loops, the predictions gate, loss and AUC charts, model history with rollback and cleanup, and *Retrain now*.
- **Checks:** reality-check events, corrections, bad-data ranges and paused coins.
- **Settings:** mode and account tests, coins and the coin picker, timeframe and horizon (with the horizon check), thresholds, sizing, stops, spending limits, learning and check settings, read-only costs from Alpaca, change password.
- **Logs:** everything the bot did, filterable to trades, warnings or errors.

Forgot the password? `python -m app.reset_password NEW_PASSWORD` (Docker: `docker compose exec bot python -m app.reset_password NEW_PASSWORD`).

---

## Files

```
deploy/               Standalone Portainer stacks (no Traefik), env template, build script
.github/workflows/    Tests, then the Docker image to GHCR
app/config.py         .env loading (HEADLESS, INTERNAL_TOKEN, keys)
app/db.py             SQLite models + runtime settings (defaults live here); upgrades old databases on start
app/alpaca_client.py  Alpaca trading + crypto market-data REST client
app/market_data.py    Hourly bar sync and storage, 4h/1d resampling, latest quotes
app/minutes.py        All 1-minute history: background, resumable download
app/mtf.py            Multi-timeframe view: 48 inputs from 1m-1d candles, no lookahead
app/features.py       Technical + BTC-context features, trade-outcome labels
app/models.py         Neural network (epoch-by-epoch, early stopping), gradient-boosted trees, ensemble blend
app/learner.py        Training, champion/challenger, calibration, threshold tuning, trade meta-model, predictions gate
app/coinpicker.py     Coin picker
app/reality.py        Reality checks, overconfidence monitor, corrections
app/brokers.py        Alpaca broker (paper/live) + offline simulator
app/engine.py         Main loop: Alpaca sync, predict, grade, trade, risk, trading lockout
app/api.py            API: dashboard login, internal-key access for the hub, /api/validate
app/static/           Standalone dashboard UI
```

## Tests

`pip install -r requirements-dev.txt && python -m pytest -q tests`. They also run before every image build.
- **Trading:** against a strict fake Alpaca. The paper trade test, buy/sell round trips with real fee and slippage records (including the later CFEE fee sync), spending limits, kill switch and pause, weak signals not trading, quantities Alpaca accepts, and the trading lockout.
- **Learning:** the trade-outcome rules (flat market, target, stop, same-hour tie, gap through the stop), finding a real pattern on unseen data, not inventing one in noise, the full train → predict → grade pipeline, and the predictions gate.
- **Multi-timeframe:** no lookahead, stale sizes left out, and old models still loading.
- **API:** login and CSRF, the hub's internal key, headless mode, and `/api/validate`.

## Notes

- The Alpaca code was tested against a simulated Alpaca API, not a real account. Run *Test paper account* first and watch the first few paper trades.
- Paper fills don't model market impact or queue position, so real results will be a bit worse.
- To start paper trading over, create a fresh paper account on alpaca.markets (you choose its starting balance there) and swap its keys in.

**Not financial advice. Paper-first by design. Use at your own risk.**
