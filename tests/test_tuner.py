"""Tests: GLMTuner — the GLM live tuning loop."""

from __future__ import annotations

import json

import pytest

from pcbp.config import BotConfig
from pcbp.engine import TradingEngine
from pcbp.glm import GLMAdvice
from pcbp.paper import PaperBroker
from pcbp.tuner import GLMTuner


class FakeGLM:
    """Scripted GLM client for deterministic tests."""

    def __init__(self, advice_sequence=None, available=True):
        self.available = available
        self.calls = 0
        self.seen_payloads = []
        self._seq = list(advice_sequence or [])

    def ask_for_tuning_advice(self, performance: dict):
        self.calls += 1
        self.seen_payloads.append(performance)
        if self._seq:
            return self._seq.pop(0)
        return GLMAdvice(ok=False, error="sequence exhausted")


def _engine(tmp_path, learning_updates: int = 500):
    cfg = BotConfig(symbols=["BTC/USD"], data_dir=str(tmp_path))
    eng = TradingEngine(cfg, PaperBroker())
    eng.stats.learning_updates = learning_updates
    return eng


def test_tuner_waits_for_interval(tmp_path):
    eng = _engine(tmp_path)
    glm = FakeGLM(advice_sequence=[GLMAdvice(ok=True), GLMAdvice(ok=True)])
    t = GLMTuner(glm, eng, interval_seconds=900.0, now=1000.0)
    assert t.maybe_poll(now=1000.0) is not None  # first poll eligible immediately
    assert glm.calls == 1
    assert t.maybe_poll(now=1400.0) is None  # within interval
    assert glm.calls == 1
    assert t.maybe_poll(now=1900.0) is not None  # interval elapsed
    assert glm.calls == 2


def test_tuner_waits_for_enough_learning(tmp_path):
    eng = _engine(tmp_path, learning_updates=10)
    glm = FakeGLM(advice_sequence=[GLMAdvice(ok=True)])
    t = GLMTuner(glm, eng, interval_seconds=60.0, min_learning_updates=100, now=0.0)
    assert t.maybe_poll(now=100.0) is None  # not enough learning yet
    assert glm.calls == 0
    eng.stats.learning_updates = 150
    assert t.maybe_poll(now=200.0) is not None


def test_tuner_applies_advice_and_journals(tmp_path):
    eng = _engine(tmp_path)
    glm = FakeGLM(
        advice_sequence=[
            GLMAdvice(
                ok=True,
                regime="trending",
                suggested_lr_multiplier=1.2,
                suggested_l2=2e-4,
            )
        ]
    )
    t = GLMTuner(glm, eng, interval_seconds=60.0, now=0.0)
    lr_before = eng.models["BTC/USD"].lr
    applied = t.maybe_poll(now=1.0)
    assert applied and any("lr" in a for a in applied)
    assert eng.models["BTC/USD"].lr == pytest.approx(lr_before * 1.2)
    assert glm.seen_payloads[0]["aggregate_directional_accuracy"] is not None
    journal = json.loads((tmp_path / "journal.jsonl").read_text().strip().splitlines()[-1])
    assert journal["type"] == "glm_advice"
    assert journal["regime"] == "trending"


def test_tuner_backs_off_on_failure(tmp_path):
    eng = _engine(tmp_path)
    glm = FakeGLM(advice_sequence=[GLMAdvice(ok=False, error="http 429")])
    t = GLMTuner(glm, eng, interval_seconds=100.0, now=0.0)
    assert t.maybe_poll(now=1000.0) is None  # failed advice
    assert t.consecutive_failures == 1
    # backoff: 100 * 2^1 = 200s after failure time
    assert t.next_eligible_at == pytest.approx(1000.0 + 200.0)
    assert t.maybe_poll(now=1100.0) is None  # still backing off
    assert t.maybe_poll(now=1201.0) is None  # seq exhausted -> another failure
    assert t.consecutive_failures == 2
    # exponential backoff: 100 * 2^2 = 400s after failure time
    assert t.next_eligible_at == pytest.approx(1201.0 + 400.0)


def test_tuner_resets_failures_after_success(tmp_path):
    eng = _engine(tmp_path)
    glm = FakeGLM(
        advice_sequence=[
            GLMAdvice(ok=False, error="http 500"),
            GLMAdvice(ok=True, regime="quiet"),
        ]
    )
    t = GLMTuner(glm, eng, interval_seconds=100.0, now=0.0)
    t.maybe_poll(now=0.0)
    assert t.consecutive_failures == 1
    t.maybe_poll(now=t.next_eligible_at + 0.1)
    assert t.consecutive_failures == 0
    assert t.successful_polls == 1


def test_tuner_never_raises_on_client_exception(tmp_path):
    class ExplodingGLM(FakeGLM):
        def ask_for_tuning_advice(self, performance):
            raise RuntimeError("connection reset")

    eng = _engine(tmp_path)
    t = GLMTuner(ExplodingGLM(), eng, interval_seconds=60.0, now=0.0)
    assert t.maybe_poll(now=1.0) is None
    assert t.consecutive_failures == 1


def test_tuner_unavailable_client_never_polls(tmp_path):
    eng = _engine(tmp_path)
    glm = FakeGLM(available=False)
    t = GLMTuner(glm, eng, interval_seconds=60.0, now=0.0)
    assert t.available is False
    assert t.maybe_poll(now=100.0) is None
    assert glm.calls == 0


def test_performance_summary_shape(tmp_path):
    eng = _engine(tmp_path)
    s = eng.performance_summary()
    assert s["aggregate_directional_accuracy"] == 0.0  # no outcomes yet
    assert s["symbols"][0]["symbol"] == "BTC/USD"
    # secrets discipline: no credential-ish fields leak into the summary
    joined = json.dumps(s)
    for banned in ("api_key", "secret", "token", "password"):
        assert banned not in joined.lower()
