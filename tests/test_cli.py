"""Tests: CLI commands and reproducible backtest regression."""

from __future__ import annotations

import json

import pytest

from pcbp.cli import main as cli_main


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as ei:
        cli_main(["--version"])
    assert ei.value.code == 0


def test_cli_backtest_runs_and_reports(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rc = cli_main(["backtest", "--bars", "300", "--seed", "42"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "directional accuracy" in out
    assert "final equity" in out


def test_cli_backtest_reproducible(tmp_path, capsys, monkeypatch):
    """Same seed => same accuracy + equity. Regression anchor."""
    monkeypatch.chdir(tmp_path)

    rc = cli_main(["backtest", "--bars", "300", "--seed", "42"])
    assert rc == 0
    out1 = capsys.readouterr().out

    # wipe data dir to prove cold-start reproducibility
    import shutil

    shutil.rmtree(tmp_path / "data", ignore_errors=True)

    rc = cli_main(["backtest", "--bars", "300", "--seed", "42"])
    assert rc == 0
    out2 = capsys.readouterr().out

    import re

    def _metric(out, pattern):
        m = re.search(pattern, out)
        assert m, f"pattern not found: {pattern}"
        return m.group(1)

    # compare numbers only (not wall-clock timing)
    assert _metric(out1, r"directional accuracy ([\d.]+%)") == _metric(
        out2, r"directional accuracy ([\d.]+%)"
    )
    assert _metric(out1, r"final equity ([\d,.]+)") == _metric(
        out2, r"final equity ([\d,.]+)"
    )


def test_cli_live_check_shows_interlocks(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rc = cli_main(["live-check", "--i-understand-live-risk"])
    out = capsys.readouterr().out
    assert "live interlocks satisfied: False" in out
    assert rc == 1


def test_cli_run_offline_paper(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(
        "symbols: ['BTC/USD']\ntrading_mode: paper\n", encoding="utf-8"
    )
    rc = cli_main(["run", "--offline", "--max-bars", "150"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "mode=paper" in out
    assert "aggregate_directional_accuracy" in out


def test_cli_run_live_without_interlocks_fails(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(
        "symbols: ['BTC/USD']\ntrading_mode: live\n", encoding="utf-8"
    )
    rc = cli_main(["run", "--offline", "--i-understand-live-risk"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "interlocks missing" in err
