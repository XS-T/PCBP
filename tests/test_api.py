"""Dashboard API: login, CSRF, the hub's internal key, headless mode, validation."""
import pytest
from fastapi.testclient import TestClient

from app import config
from app.api import app
from app.auth import ensure_admin

H = {"X-Requested-With": "dashboard"}
HUB = {"X-Internal-Token": "i" * 32, "X-Acting-User": "alice"}


@pytest.fixture
def client():
    ensure_admin()
    return TestClient(app)


def test_login_and_csrf(client):
    assert client.get("/api/status").status_code == 401
    assert client.post("/api/login", json={"username": "admin", "password": "wrong-password"}).status_code == 401
    assert client.post("/api/login", json={"username": "admin", "password": "test-password-123"}).status_code == 200
    assert client.get("/api/status").status_code == 200
    assert client.post("/api/trading", json={"enabled": False}).status_code == 403, "state changes need the CSRF header"
    assert client.post("/api/trading", json={"enabled": False}, headers=H).status_code == 200


def test_internal_token_lets_the_hub_act(client, caplog):
    assert client.get("/api/status", headers={"X-Internal-Token": "x" * 32}).status_code == 401
    assert client.get("/api/status", headers=HUB).status_code == 200
    r = client.post("/api/trading", json={"enabled": False}, headers=HUB)
    assert r.status_code == 200
    from app.db import Event, session
    with session() as s:
        last = s.query(Event).order_by(Event.id.desc()).first()
    assert "hub:alice" in last.message, "actions are logged with the hub user who made them"
    assert client.post("/api/password", json={"current": "x", "new": "y" * 12}, headers=HUB).status_code == 400


def test_short_internal_token_is_refused(client, monkeypatch):
    monkeypatch.setattr(config, "INTERNAL_TOKEN", "short")
    assert client.get("/api/status", headers={"X-Internal-Token": "short"}).status_code == 401


def test_headless_has_no_pages_or_password_login(client, monkeypatch):
    monkeypatch.setattr(config, "HEADLESS", True)
    assert client.get("/").status_code == 404
    assert client.get("/login").status_code == 404
    assert client.post("/api/login", json={"username": "admin", "password": "test-password-123"}).status_code == 404
    assert client.get("/healthz").status_code in (200, 503)
    assert client.get("/api/status", headers=HUB).status_code == 200


def test_validate_reports_every_check(client):
    r = client.get("/api/validate", headers=HUB)
    assert r.status_code == 200
    body = r.json()
    names = [c["name"] for c in body["checks"]]
    for must in ("Engine running", "Market data fresh", "Model trained", "Grading predictions (learning from outcomes)",
                 "Kill switch clear"):
        assert must in names
    assert all(c["level"] in ("ok", "warn", "fail") for c in body["checks"])
