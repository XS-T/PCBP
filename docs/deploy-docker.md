# Deploying PCBP with Docker / Portainer

**Running PCBP together with CPTB and the Predictions Bot?** Use the single
combined stack in [XS-T/Predictions-Bot](https://github.com/XS-T/Predictions-Bot)
(its `deploy/README.md`) instead of these files. The Predictions Bot is the
hub: the only container on Traefik and the one dashboard for all three bots.
PCBP runs there as the trading loop only (`PCBP_ROLE=bot`) with its control API
on the private `bots` network; its own dashboard isn't run. That stack also
copies your existing `pcbp_data` volume across once and leaves the original
untouched.

On its own, PCBP ships two variants. Both run one hardened container (bot loop
+ dashboard supervised by `docker-entrypoint.sh`) on a private Docker network
called `bots`, shared with the other bots, with **no reverse proxy**:

| Variant | Files | Image | Best for |
|---|---|---|---|
| A — compose | `docker-compose.yml` + `.env` | built locally from the `Dockerfile` | a host with the repo checked out and `docker compose` |
| B — Portainer | `portainer/stack.yml` | prebuilt, pulled from GHCR | a host managed via Portainer |

Every variant is a *packaging* of the same thing: the container runs
`pcbp run --loop` + `pcbp dashboard` with the same live-trading interlocks,
the same `data_dir` volume (`pcbp_data`) and the same paper-first defaults as a
bare-metal install. Nothing about the bot changes under Docker.

> **The dashboard has no built-in authentication.** It is read-only but
> information-rich (positions, equity curve, journal, kill-switch state). In a
> container it must bind `0.0.0.0` inside the container, so both variants
> publish it on the host's **`127.0.0.1` only**: reach it with an SSH tunnel
> (`ssh -L 8501:127.0.0.1:8501 you@host`). For access from outside, use the
> combined stack, where only the hub is exposed (Traefik, HTTPS, 2FA). Don't
> change the port mapping to `0.0.0.0`: anyone who can reach the host could
> read your trading data.

---

## Before any variant

**Secrets:** Alpaca paper keys and the optional `ZAI_API_KEY` are env-only
(`.env` / Portainer stack variables). Never commit them. Live trading keeps
all four interlocks (see README "Going live") — the packaging adds none and
removes none. With no Alpaca keys the container runs the offline paper
simulator (`PCBP_OFFLINE=auto`): it boots safely with zero secrets — but then
it learns from simulated prices, not real ones.

## Control API (used by the Predictions Bot hub)

The bot loop can expose a small JSON control API for a trusted controller on
a private network. It is **off** unless both are set:

```
PCBP_API_PORT=8502
PCBP_API_TOKEN=<random secret, 16+ characters>
PCBP_API_HOST=0.0.0.0      # inside a container on the private bots network only
```

Every request except `GET /healthz` needs `X-Internal-Token: <token>`. It
reads live engine state (`/api/status`, `/api/journal`, `/api/validate`) and
can change only bounded things (`/api/control/pause`, `/kill`, `/close`,
`/overrides`). While paused, the bot keeps predicting and learning but places
no orders. The kill switch is the same persisted latch the drawdown guard uses,
and every change is journaled with who made it. State lives in
`<data_dir>/control.json`. Never publish this port.

The combined stack in XS-T/Predictions-Bot runs PCBP with `PCBP_ROLE=bot` and
this API; the hub is then PCBP's only dashboard.

## Variant A — docker compose (repo on the host)

```bash
git clone https://github.com/XS-T/PCBP && cd PCBP
cp .env.example .env       # then add your Alpaca paper keys (optional)
docker compose up -d --build
docker compose ps          # app "healthy"
```

- Compose builds the image from the repo `Dockerfile` and mounts
  `./config.yaml` (if present) read-only.
- Dashboard: `http://127.0.0.1:8501/` on the host. Health: `/healthz`.
- Data lives in the named volume `pcbp_data` (fixed name, so a later Portainer
  or combined stack reuses the same data).

**No config.yaml?** The container falls back to built-in defaults (paper mode,
data under `/app/data`) and says so in the logs — safe to run without one.

**Updating:** `git pull && docker compose up -d --build`. Learned state in
`pcbp_data` survives; the update is a normal rolling restart. Older model
checkpoints are upgraded on start (linear → neural, 12 → 52 inputs), each
backed up first to `models/backup/` in the volume.

**First run:** expect no trades for about a day. Each coin needs 1,000 graded
predictions with 53%+ recent accuracy before it can buy; the journal (and the
dashboard) record when each coin unlocks.

## Variant B — Portainer

1. Get the image: it is published automatically to GHCR by CI
   (`ghcr.io/xs-t/pcbp`). Alternatively build on the host:
   ```bash
   git clone https://github.com/XS-T/PCBP && cd PCBP
   docker build -t pcbp:local .     # then use APP_IMAGE=pcbp:local
   ```
2. Portainer → **Stacks → Add stack** → *Web editor* → paste
   `portainer/stack.yml`.
3. Under **Environment variables** either click **Load variables from .env
   file** with a filled-in copy of `portainer/stack.env.example`, or add by
   hand: `APP_IMAGE` (+ optional `DASHBOARD_PORT`, `ALPACA_API_KEY_ID`,
   `ALPACA_API_SECRET_KEY`, `ZAI_API_KEY`).
4. **Deploy the stack.**

The stack is Portainer-CE-safe: no build step, no `.env` file next to the
compose file, no relative bind mounts (CE runs stacks from an internal tmp
path where relative mounts break).

**Custom config:** Portainer CE can't bind-mount a repo-relative
`config.yaml`. Either ship defaults (fine for paper), or create a Docker
**config object** and add to the app service:
```yaml
    configs: [pcbp-config]
    # and under top-level configs: pcbp-config: { external: true }
```

## Migrating an existing bare-metal setup into a container

Existing PCBP users have a `data/` directory with learned state (journal,
model checkpoints, rolling windows, risk latch) and a `config.yaml`. They
must not cold-restart the bot.

1. **Stop the bot cleanly** (`Ctrl-C` / SIGTERM) so the final memory state is
   persisted — the same requirement as any restart.
2. **Seed the volume once** (host with repo + existing `./data`):
   ```bash
   docker volume create pcbp_data
   docker run --rm -v pcbp_data:/data -v "$PWD/data:/src" alpine \
       cp -a /src/. /data/
   ```
   Portainer-only host: `cp -a` the data into `/var/lib/docker/volumes/pcbp_data/_data`
   on the host instead.
3. Deploy any variant. The container picks up the memory where the bare-metal
   bot left off (fixed volume name `pcbp_data` is shared by both variants and
   copied by the combined hub stack).
4. Keep your `config.yaml`: variant A mounts `./config.yaml` read-only;
   variant B can use a Docker config object or start from defaults and
   re-create settings.
5. **Rollback** is trivial: `docker compose down` (or remove the stack —
   **keep the volumes**), then run the bare-metal bot again with the same
   `data/`. The journal/checkpoint formats are unchanged by containerisation.

## Operations

- **Health:** container `HEALTHCHECK` polls `http://127.0.0.1:8501/healthz`
  (liveness-only probe — it never touches the data dir). The Predictions Bot
  hub uses the same path to show whether PCBP is up.
- **Clean shutdown:** `STOPSIGNAL SIGTERM`; the entrypoint forwards SIGTERM to
  bot + dashboard, the bot persists memory, the dashboard exits cleanly.
  `docker stop` (default 10s grace) is enough — a hung container that gets
  SIGKILLed shows exit code 137.
- **Logs:** `docker compose logs -f app` / Portainer → Logs.
- **Backups:** everything that matters is in the `pcbp_data` volume:
  ```bash
  docker run --rm -v pcbp_data:/data -v "$PWD":/backup alpine \
      tar czf /backup/pcbp-data-$(date +%F).tar.gz -C /data .
  ```
- **Windows/macOS Docker Desktop:** everything works, but bind-mount
  performance for `./data` is poor — the named-volume approach here is chosen
  deliberately; don't swap it for a bind mount.

## Image details (both variants)

- Multi-stage build: compilers/pip caches never reach the runtime image.
- Runs as non-root user `pcbp` (uid 900); container filesystem **read-only**
  with only `/app/data` writable and `/tmp` a tmpfs; all Linux capabilities
  dropped; `no-new-privileges`.
- `PCBP_ROLE` env: `all` (default) = bot + dashboard, `bot` = loop only,
  `dashboard` = dashboard only — for splitting roles across containers.
- `PCBP_OFFLINE=auto` (default): paper-trade on the built-in simulator unless
  Alpaca keys are present. No surprise live boots — live keeps the four
  interlocks, which inside a container additionally require the ack file in
  the data volume and `PCBP_ALLOW_LIVE=yes` in the environment.

## Verifying a deployment

```bash
curl -fsS http://127.0.0.1:8501/healthz     # {"ok": true, ...} (on the host)
docker inspect --format '{{.State.Health.Status}}' <app-container>   # healthy
docker stop -t 30 <app-container> && docker inspect \
  --format '{{.State.ExitCode}}' <app-container>                     # 0 = clean SIGTERM drain
```

CI (`.github/workflows/docker-publish.yml`) lints both variants and runs the
test suite first. On pull requests it then builds the image and runs exactly
this boot + SIGTERM smoke under the same hardening flags, without publishing;
pushes to `main` publish `ghcr.io/xs-t/pcbp:latest`.
