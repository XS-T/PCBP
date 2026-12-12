# Deploying on Portainer

**Running all three bots (CPTB, PCBP and the Predictions Bot)?** Use the single combined stack in [XS-T/Predictions-Bot](https://github.com/XS-T/Predictions-Bot) (`deploy/README.md` there) instead of these files. There, the Predictions Bot is the hub: the only container on Traefik and the one dashboard for all three bots. PCBP runs headless (`HEADLESS=true`), with no pages, no login and no published port, and is controlled from the hub's PCBP page. That stack also copies your existing PCBP volume across once without touching the original.

The stacks below run PCBP **on its own**, with its own dashboard on a port. They have no Traefik configuration; the bot joins a private Docker network called `bots`.

Pick one row:

| Your setup | How the image gets built | Stack file |
|---|---|---|
| Portainer | Portainer builds it from your Git repo | `deploy/portainer/stack-git.yml` |
| Portainer | Prebuilt image (GHCR or built on the host) | `deploy/portainer/stack-image.yml` |

Every stack:
- keeps the bot's data (database, models, secret key) in a named volume, `pcbp-data`, so it survives redeploys and updates;
- has a health check (`/healthz`), so Portainer shows the container as healthy or unhealthy;
- reads all settings from Portainer's stack environment variables. A template with every variable is in `deploy/stack.env.example`.

Required variables: `ADMIN_PASSWORD`, `ALPACA_PAPER_KEY`, `ALPACA_PAPER_SECRET`.

---

## Option A: build from your Git repo (easiest)

1. Push this project to a GitHub repo. It can be private.
2. In Portainer: **Stacks → Add stack** → name it `pcbp` → **Repository**.
   - Repository URL: `https://github.com/XS-T/PCBP`
   - Reference: `refs/heads/main`
   - Compose path: `deploy/portainer/stack-git.yml`
   - For a private repo: turn on **Authentication** and use a GitHub token with repo read access.
3. Under **Environment variables**, click **Load variables from .env file** and upload your filled-in copy of `deploy/stack.env.example`, or add the variables one by one.
4. **Deploy the stack.** The first build takes a few minutes, mostly installing pandas and scikit-learn.
5. Optional: turn on **GitOps updates** (polling or webhook), so pushing to `main` redeploys automatically.

## Option B: prebuilt image

**Option B1: GitHub builds it for you.** `.github/workflows/docker-publish.yml` builds `ghcr.io/xs-t/pcbp:latest` (amd64 + arm64) on every push to `main`. GHCR image names are always lowercase.

1. Push to GitHub, then wait for the **docker-publish** action to finish (Actions tab, green tick).
2. **A private repo makes a private image.** If Portainer already pulls your other private GHCR images, skip this step. Otherwise do one of these:
   - **Give Portainer a login (keeps it private):**
     1. On GitHub: Settings → Developer settings → Personal access tokens → **Tokens (classic)** → Generate new token (classic). Tick only `read:packages`. GitHub Packages don't accept fine-grained tokens.
     2. In Portainer: **Registries → Add registry → Custom registry**. Name it `GHCR`, set the registry URL to `ghcr.io`, and turn on authentication. Username: `XS-T`. Password: the token. Save. (Newer Portainer versions also offer a **GitHub** registry type; use the same username and token.)
   - **Or make the image public:** GitHub → your profile → **Packages → pcbp → Package settings → Change visibility → Public**. The code stays private; only the built image becomes pullable by anyone.
3. **Stacks → Add stack → Web editor.** Paste `deploy/portainer/stack-image.yml`. `BOT_IMAGE` already defaults to `ghcr.io/xs-t/pcbp:latest`.
4. To update later: open the stack, click **Update the stack**, and tick **Re-pull image**. Or set `PULL_POLICY=always`.

**"error from registry: unauthorized"** means GHCR refused the pull. GHCR gives the same answer for an image name that doesn't exist, so check, in this order:
1. `BOT_IMAGE` is exactly `ghcr.io/xs-t/pcbp:latest`. Older copies of these stack files defaulted to the placeholder `ghcr.io/your-github-user/...`, which always fails this way.
2. The docker-publish action has finished (Actions tab, green tick).
3. Portainer can see the image: if it already pulls your other private GHCR images, it can pull this one too; otherwise do step 2 above.
4. The token has `read:packages` and is a classic token, not a fine-grained one.

**Option B2: build on the Portainer host.** Copy the project to the server and run `sh deploy/build-image.sh` there. Then use the image stack with `BOT_IMAGE=pcbp:latest`.

---

## Dashboard address

The dashboard is on `http://<server-ip>:8000`. Change the port with `BOT_PORT`.

That's plain HTTP, so keep it on your home LAN or reach it over a VPN or SSH tunnel. Don't port-forward it to the internet. For HTTPS from outside, use the combined stack, where the hub is the only thing exposed (behind Traefik, with 2FA).

---

## After it's running

- **Logs:** Portainer → Containers → pcbp → Logs. If you didn't set `ADMIN_PASSWORD`, the deploy is refused, so you'll never get a random password you can't find.
- **First start** downloads every hourly bar Alpaca has, trains the first model, then downloads all 1-minute history in the background (roughly 150–250 MB per coin) and retrains once it's complete. Watch the status strip and the Learning tab.
- **No trades at first is normal.** The bot buys nothing until its predictions have proven accurate (300+ graded predictions, AUC 0.55+, honest confidence). The status strip and the Checks tab say what it's waiting for.
- **Check trading works:** Settings → **Run paper trade test**. It places a real paper order even while trading is locked.
- **Reset the dashboard password:** Containers → pcbp → **Console** (`/bin/sh`) → `python -m app.reset_password NEW_PASSWORD`.
- **Back up** the `pcbp-data` volume: Volumes → pcbp-data, or `docker run --rm -v pcbp-data:/d -v $PWD:/b alpine tar czf /b/pcbp-data.tgz -C /d .`.
- **Moving from Windows:** copy `data/bot.db` and `data/models/` into the volume to keep the bot's history and what it has learned.

Keys you enter as Portainer stack variables are stored in Portainer's database and shown to anyone with access to that stack. Give the bot its own Alpaca keys, and don't enable live keys until you're ready.
