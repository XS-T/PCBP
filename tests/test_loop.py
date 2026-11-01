"""Tests: continuous loop mode."""

from __future__ import annotations

import pytest

from pcbp.cli import main as cli_main


def test_cli_loop_mode_offline(tmp_path, capsys, monkeypatch):
    """Loop mode with bounded iterations must run, learn, and persist."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(
        "symbols: ['BTC/USD']\ntrading_mode: paper\npoll_seconds: 0.01\n",
        encoding="utf-8",
    )
    rc = cli_main(["run", "--offline", "--loop", "--max-iterations", "5"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "loop mode" in out
    assert "aggregate_directional_accuracy" in out
    # memory persisted for restart continuation
    assert (tmp_path / "data" / "models" / "model_BTC_USD.json").exists()


def test_cli_loop_mode_continues_from_memory(tmp_path, capsys, monkeypatch):
    """Second loop run must resume the same model, not start over."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(
        "symbols: ['BTC/USD']\ntrading_mode: paper\npoll_seconds: 0.01\n",
        encoding="utf-8",
    )
    rc = cli_main(["run", "--offline", "--loop", "--max-iterations", "5"])
    assert rc == 0
    ckpt = tmp_path / "data" / "models" / "model_BTC_USD.json"
    import json

    updates_run1 = json.loads(ckpt.read_text())["stats"]["n_updates"]

    rc = cli_main(["run", "--offline", "--loop", "--max-iterations", "5"])
    assert rc == 0
    updates_run2 = json.loads(ckpt.read_text())["stats"]["n_updates"]
    assert updates_run2 > updates_run1  # continued learning, not a restart


def test_next_synthetic_bar_deterministic(tmp_path):
    from pcbp.synth import next_synthetic_bar, synthetic_bars

    window = synthetic_bars(n=35, seed=7)
    b1 = next_synthetic_bar("BTC/USD", window)
    b2 = next_synthetic_bar("BTC/USD", window)
    assert b1 == b2  # same state -> same next bar


def test_next_synthetic_bar_extends_timestamp(tmp_path):
    from pcbp.synth import next_synthetic_bar, synthetic_bars

    window = synthetic_bars(n=35, seed=7)
    b = next_synthetic_bar("BTC/USD", window)
    assert b.ts == window[-1].ts + 60.0
