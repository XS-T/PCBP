"""Static config from environment (.env). Runtime-tunable settings live in the DB (see db.DEFAULT_SETTINGS)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv():
    env = BASE_DIR / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = DATA_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DB_URL = os.getenv("DB_URL", f"sqlite:///{(DATA_DIR / 'bot.db').as_posix()}")

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))
# IPs allowed to set X-Forwarded-For. "*" only when the container is reachable solely through a proxy (Traefik).
FORWARDED_ALLOW_IPS = os.getenv("FORWARDED_ALLOW_IPS", "127.0.0.1")

# Auth
SECRET_KEY = os.getenv("SECRET_KEY", "")
ADMIN_USER = os.getenv("ADMIN_USER", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")
SESSION_HOURS = int(os.getenv("SESSION_HOURS", "12"))
# Serving under a sub-path, e.g. "/cptb" when the Predictions Bot hub passes this dashboard through.
# Empty (the default) = served at the site root, as before.
_bp = os.getenv("BASE_PATH", "").strip().strip("/")
BASE_PATH = f"/{_bp}" if _bp else ""
# Managed by the Predictions Bot hub: the hub's server calls this bot's API with this shared secret
# (header X-Internal-Token), over the private Docker network. Empty = off. 16+ characters.
INTERNAL_TOKEN = os.getenv("INTERNAL_TOKEN", "").strip()
# Headless: no dashboard pages or password logins at all; only the internal-token API and /healthz.
# Used inside the combined stack, where the hub is the only dashboard.
HEADLESS = os.getenv("HEADLESS", "false").strip().lower() in ("1", "true", "yes")
# Login cookie name. Bots sharing one domain (behind the hub) need different names so logins don't collide.
COOKIE_NAME = os.getenv("COOKIE_NAME", "cb_session")
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").lower() == "true"

# Alpaca. Paper and live are separate accounts with separate key pairs.
ALPACA_PAPER_KEY = os.getenv("ALPACA_PAPER_KEY", "")
ALPACA_PAPER_SECRET = os.getenv("ALPACA_PAPER_SECRET", "")
ALPACA_LIVE_KEY = os.getenv("ALPACA_LIVE_KEY", "")
ALPACA_LIVE_SECRET = os.getenv("ALPACA_LIVE_SECRET", "")

# "alpaca" (real market data) or "synthetic" (offline demo with a local simulator, no keys needed)
DATA_SOURCE = os.getenv("DATA_SOURCE", "alpaca")


def alpaca_keys(env: str):
    return (ALPACA_PAPER_KEY, ALPACA_PAPER_SECRET) if env == "paper" else (ALPACA_LIVE_KEY, ALPACA_LIVE_SECRET)


def data_keys():
    """Market data works with either key pair; prefer paper."""
    return alpaca_keys("paper") if ALPACA_PAPER_KEY else alpaca_keys("live")
