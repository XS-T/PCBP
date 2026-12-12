"""Entry point: python -m app.main"""
import uvicorn

from . import config
from .auth import ensure_admin
from .db import init_db, log


def main():
    init_db()
    ensure_admin()
    from .api import app
    from .engine import engine
    from .learner import brain

    brain.load()
    engine.start()
    log(f"Dashboard on http://{config.HOST}:{config.PORT}  (data source: {config.DATA_SOURCE})")
    # Behind Traefik, trust X-Forwarded-For from the proxy so login rate-limiting sees real client IPs.
    uvicorn.run(app, host=config.HOST, port=config.PORT, log_level="warning", proxy_headers=True,
                forwarded_allow_ips=config.FORWARDED_ALLOW_IPS)


if __name__ == "__main__":
    main()
