# Deploying PCBP with Docker / Portainer / Traefik

PCBP ships three deployment variants. All of them run one hardened container
(bot loop + dashboard supervised by `docker-entrypoint.sh`) behind Traefik for
HTTPS; they differ only in **who owns Traefik** and **who builds the image**.

| Variant | Files | Traefik | Image | Best for |
|---|---|---|---|---|
| A — compose | `docker-compose.yml` + `.env` | in-stack (this repo's config) | built locally from the `Dockerfile` | a host with the repo checked out and `docker compose` |
| B — Portainer, fresh | `portainer/stack.yml` | in-stack (this repo's config) | prebuilt, pulled from GHCR | a fresh host managed via Portainer |
| C — Portainer, existing Traefik | `portainer/stack-existing-traefik.yml` | yours already running | prebuilt, pulled from GHCR | a host that already proxies other stacks |

Every variant is a *packaging* of the same thing: the container runs
`pcbp run --loop` + `pcbp dashboard` with the same live-trading interlocks,
the same `data_dir` volume (`pcbp_data`) and the same paper-first defaults as a
bare-metal install. Nothing about the bot changes under Docker.

> **Read this before exposing the dashboard.** The PCBP dashboard has **no
> built-in authentication** and is read-only but information-rich (positions,
> equity curve, journal, kill-switch state). On bare metal it binds
> `127.0.0.1` and never leaves the machine. In a container it *must* bind
> `0.0.0.0` (that is PCBP's documented loopback-by-default security property
> being deliberately overridden), so every variant here publishes it **only**
> through Traefik, **only** over TLS, and **only** behind the mandatory
> `dash-auth` HTTP basic-auth middleware. The app container publishes no ports
> at all. If you remove the auth middleware, anyone who can reach the domain
> can read your trading data. The container prints an explicit non-loopback
> warning at boot on purpose.

---

## Before any variant

1. **DNS:** point your chosen domain (e.g. `pcbp.example.com`) A/AAAA at the
   host, and open 80/tcp + 443/tcp + 443/udp (HTTP/3) to it.
2. **Basic-auth users** (mandatory in every variant):
   ```bash
   htpasswd -nbB admin 'choose-a-long-password'
   # -> admin:$apr1$Qm1H...$YqPw.../
   ```
   Paste that output **raw, with single `$`** into `DASHBOARD_USERS`
   (compose/Portainer do the escaping correctly themselves — do **not** double
   the `$` by hand). Multiple users: comma-separate the whole list.
3. **Secrets:** Alpaca paper keys and the optional `ZAI_API_KEY` are env-only
   (`.env` / Portainer stack variables). Never commit them. Live trading keeps
   all four interlocks (see README "Going live") — the packaging adds none and
   removes none. With no Alpaca keys the container happily runs the offline
   paper simulator (`PCBP_OFFLINE=auto`): it boots safely with zero secrets.

## Variant A — docker compose (repo on the host)

```bash
git clone https://github.com/XS-T/PCBP && cd PCBP
cp .env.example .env       # then edit: DOMAIN, ACME_EMAIL, DASHBOARD_USERS
docker compose up -d --build
docker compose ps          # traefik + app both "healthy"
```

- Compose builds the image from the repo `Dockerfile`, mounts
  `./config.yaml` (if present) read-only and `./traefik/dynamic.yml` into
  Traefik for modern-TLS options.
- The `:?` guards in `docker-compose.yml` make an unedited `.env` fail with a
  guiding message instead of deploying a broken stack.
- Dashboard: `https://<DOMAIN>/` (redirect from http:// is automatic).
  Health: `https://<DOMAIN>/healthz`.
- Data lives in the named volume `pcbp_data`; Let's Encrypt certs in
  `pcbp_letsencrypt`. Both have fixed names so a later Portainer stack reuses
  the same data.

**No config.yaml?** The container falls back to built-in defaults (paper mode,
data under `/app/data`) and says so in the logs — safe to run without one.

**Updating:** `git pull && docker compose up -d --build`. Learned state in
`pcbp_data` survives; the update is a normal rolling restart.

## Variant B — Portainer, fresh host (stack ships its own Traefik)

1. Get the image: it is published automatically to GHCR by CI
   (`ghcr.io/xs-t/pcbp`). Alternatively build on the host:
   ```bash
   git clone https://github.com/XS-T/PCBP && cd PCBP
   docker build -t pcbp:local .     # then push to a registry Portainer can pull
   ```
2. Portainer → **Stacks → Add stack** → *Web editor* → paste
   `portainer/stack.yml`.
3. Under **Environment variables** either click **Load variables from .env
   file** with a filled-in copy of `portainer/stack.env.example`, or add by
   hand: `APP_IMAGE`, `DOMAIN`, `ACME_EMAIL`, `DASHBOARD_USERS`
   (+ optional `ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY`, `ZAI_API_KEY`).
4. **Deploy the stack.**

The stack is Portainer-CE-safe: no build step, no `.env` file next to the
compose file, no relative bind mounts (CE runs stacks from an internal tmp
path where relative mounts break). The Traefik "modern TLS + compress" config
that compose mounts as a file is instead inlined as container labels.

**Custom config:** Portainer CE can't bind-mount a repo-relative
`config.yaml`. Either ship defaults (fine for paper), or create a Docker
**config object** and add to the app service:
```yaml
    configs: [pcbp-config]
    # and under top-level configs: pcbp-config: { external: true }
```

## Variant C — Portainer behind an existing Traefik

For hosts that already run Traefik for other services — PCBP joins it instead
of stacking a second proxy.

1. Your Traefik must watch a Docker network (typically `traefik`) with
   `exposedByDefault=false`, have an HTTPS entrypoint (typically `websecure`)
   and a certificate resolver (typically `letsencrypt`). Traefik **≥ 3.6.1**
   if the host runs Docker Engine 29+.
2. Portainer → **Stacks → Add stack** → paste
   `portainer/stack-existing-traefik.yml`.
3. Environment variables: `APP_IMAGE`, `DOMAIN`, `DASHBOARD_USERS`
   (+ optional keys), and if your names differ from the defaults:
   - `TRAEFIK_NETWORK` (default `traefik`) — the network your Traefik watches
   - `TRAEFIK_ENTRYPOINT` (default `websecure`)
   - `TRAEFIK_CERTRESOLVER` (default `letsencrypt`)
4. **Deploy the stack.**

The stack attaches the app to that network as `external: true` and labels the
container; *your* Traefik does TLS + routing. `ACME_EMAIL` is unused here —
your resolver already has it.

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
   bot left off (fixed volume name `pcbp_data` is shared by all variants).
4. Keep your `config.yaml`: variant A mounts `./config.yaml` read-only;
   variants B/C can use a Docker config object or start from defaults and
   re-create settings.
5. **Rollback** is trivial: `docker compose down` (or remove the stack —
   **keep the volumes**), then run the bare-metal bot again with the same
   `data/`. The journal/checkpoint formats are unchanged by containerisation.

## Operations

- **Health:** container `HEALTHCHECK` polls `http://127.0.0.1:8501/healthz`
  (liveness-only probe — it never touches the data dir). Traefik's
  load-balancer health check uses the same path.
- **Clean shutdown:** `STOPSIGNAL SIGTERM`; the entrypoint forwards SIGTERM to
  bot + dashboard, the bot persists memory, the dashboard exits cleanly.
  `docker stop` (default 10s grace) is enough — a hung container that gets
  SIGKILLed shows exit code 137.
- **Logs:** `docker compose logs -f app` / Portainer → Logs. Traefik access
  logs are JSON with headers dropped (no cookies/auth headers recorded).
- **Backups:** everything that matters is in the `pcbp_data` volume:
  ```bash
  docker run --rm -v pcbp_data:/data -v "$PWD":/backup alpine \
      tar czf /backup/pcbp-data-$(date +%F).tar.gz -C /data .
  ```
- **Certificates:** stored in `pcbp_letsencrypt` (variant A/B); re-issued
  automatically. Do not delete that volume casually — Let's Encrypt rate
  limits make re-issuing bursts annoying.
- **Windows/macOS Docker Desktop:** everything works, but bind-mount
  performance for `./data` is poor — the named-volume approach here is chosen
  deliberately; don't swap it for a bind mount.

## Image details (all variants)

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
curl -fsS https://<DOMAIN>/healthz          # {"ok": true, ...} once authed, or via LB probe
docker inspect --format '{{.State.Health.Status}}' <app-container>   # healthy
docker stop -t 30 <app-container> && docker inspect \
  --format '{{.State.ExitCode}}' <app-container>                     # 0 = clean SIGTERM drain
```

CI (`.github/workflows/docker-publish.yml`) lints all three variants on every
PR and, on PRs, builds the image and runs exactly this boot + SIGTERM smoke
under the same hardening flags.
