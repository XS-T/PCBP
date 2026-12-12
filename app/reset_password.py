"""Reset the dashboard password from the command line:  python -m app.reset_password NEW_PASSWORD"""
import sys

from sqlalchemy import select

from .auth import hash_pw
from .db import User, init_db, session

if __name__ == "__main__":
    if len(sys.argv) != 2 or len(sys.argv[1]) < 10:
        sys.exit("Usage: python -m app.reset_password NEW_PASSWORD   (10+ characters)")
    init_db()
    with session() as s:
        u = s.scalars(select(User)).first()
        if not u:
            sys.exit("No user yet — just start the bot; it creates one from .env")
        u.password_hash = hash_pw(sys.argv[1])
        u.token_version += 1
        print(f"Password reset for '{u.username}'. All sessions logged out.")
