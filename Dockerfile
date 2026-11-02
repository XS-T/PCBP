# PCBP — Predictive Crypto Bot Platform
#   docker compose up -d --build      (see docker-compose.yml + docs/deploy-docker.md)
#
# Base image pinned literally (not via ARG) in both FROM lines so Dependabot's
# docker updater can track and bump it. Slim keeps glibc + certifi-free HTTPS
# working (numpy/PyYAML wheels are manylinux); distroless needs the exact
# Python tag — alpine would need a source-built numpy (slow, fragile).
FROM python:3.13-slim-bookworm AS build
WORKDIR /app
COPY pyproject.toml README.md requirements.txt ./
COPY pcbp ./pcbp
# Wheel cache dir stays in the build stage; the runtime copies only site-packages.
RUN pip install --no-cache-dir --prefix=/install .

# ---------- runtime ----------
FROM python:3.13-slim-bookworm
# PCBP_ROLE: all (default) = bot loop + dashboard in one supervised container,
#            bot = trading loop only, dashboard = dashboard only.
# PCBP_OFFLINE=auto: paper-trade against the built-in simulator unless Alpaca
# keys are present — the container must boot safely with zero secrets.
ENV PYTHONUNBUFFERED=1 \
    PCBP_ROLE=all \
    PCBP_OFFLINE=auto \
    PCBP_DASHBOARD_HOST=0.0.0.0 \
    PCBP_DASHBOARD_PORT=8501 \
    PCBP_CONFIG=/app/config/config.yaml \
    PCBP_DATA_DIR=/app/data
WORKDIR /app
COPY --from=build /install /usr/local
COPY --chown=root:root docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod 0755 /usr/local/bin/docker-entrypoint.sh \
    && useradd --system --uid 900 --no-create-home --shell /usr/sbin/nologin pcbp \
    # Only the data dir is writable, and only by the app user. config/ is
    # mounted read-only; everything else is root-owned and immutable.
    && mkdir -p /app/data /app/config \
    && chown pcbp:pcbp /app/data \
    && chmod 700 /app/data
USER pcbp
VOLUME ["/app/data"]
EXPOSE 8501
# stdlib urllib probe — no curl/wget needed in the image. The dashboard answers
# /healthz (liveness only, never touches data_dir).
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PCBP_DASHBOARD_PORT','8501')+'/healthz',timeout=4)"
STOPSIGNAL SIGTERM
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
# no CMD: the entrypoint derives the command from PCBP_ROLE
