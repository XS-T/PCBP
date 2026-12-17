FROM python:3.12-slim

LABEL org.opencontainers.image.title="pcbp" \
      org.opencontainers.image.description="Self-learning crypto trading bot for Alpaca with a web dashboard"

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=2 \
    HOST=0.0.0.0 PORT=8000 DATA_DIR=/data

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Run as an unprivileged user. A named volume mounted at /data inherits this ownership on first use.
RUN useradd --uid 10001 --create-home bot && mkdir -p /data && chown -R bot:bot /data /app
USER bot

VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status == 200 else 1)"
CMD ["python", "-m", "app.main"]
