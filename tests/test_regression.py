"""Tests: regression gate (pcbp regression / pcbp.regression)."""

from __future__ import annotations

import re
import subprocess
import sys

import pytest

import pcbp.regression as reg
from pcbp.cli import main as cli_main


def test_stage_bench_passes_on_current_behavior():
    """The bench gate must pass against the bot as shipped, and every
    threshold must sit at least 2pp below the live-measured value for the
    exact gate configuration (bench is deterministic, so this is the
    empirical-grounding policy enforced as code)."""
    stage, result = reg.stage_bench()
    assert stage.passed, stage.detail
    assert result.mean_accuracy > reg.BENCH_MEAN_FLOOR
    assert all(
        r.directional_accuracy > reg.BENCH_SEED_FLOOR for r in result.seeds
    )
    # policy: >= 2pp below measured mean and measured worst seed
    assert reg.BENCH_MEAN_FLOOR <= result.mean_accuracy - 0.02
    worst = min(r.directional_accuracy for r in result.seeds)
    assert reg.BENCH_SEED_FLOOR <= worst - 0.02


def test_stage_regime_shift_passes_on_current_behavior():
    """Shift gate passes on shipped behavior AND the threshold sits at
    least 2pp below the measured post-shift accuracy (policy as code)."""
    stage, r = reg.stage_regime_shift()
    assert stage.passed, stage.detail
    assert r.post_shift_accuracy > reg.SHIFT_POST_FLOOR
    assert reg.SHIFT_POST_FLOOR <= r.post_shift_accuracy - 0.02


def test_stage_pytest_detects_pass(tmp_path):
    """A repo with a passing test must produce a PASS stage."""
    (tmp_path / "test_dummy_ok.py").write_text(
        "def test_ok():\n    assert True\n", encoding="utf-8"
    )
    stage = reg.stage_pytest(repo_root=tmp_path)
    assert stage.passed, stage.detail


def test_stage_pytest_detects_failure(tmp_path):
    """A repo containing a failing test must produce a FAIL stage."""
    (tmp_path / "test_dummy_fail.py").write_text(
        "def test_fails():\n    assert False\n", encoding="utf-8"
    )
    stage = reg.stage_pytest(repo_root=tmp_path)
    assert not stage.passed


def test_regression_gate_exit_code_reflects_failure(monkeypatch, capsys):
    """Gate must exit non-zero when any stage fails, with a summary."""
    monkeypatch.setattr(
        reg, "stage_bench",
        lambda: (reg.StageResult("bench-gate", False, "mean below floor", 0.0),
                 None),
    )
    monkeypatch.setattr(reg, "stage_regime_shift", lambda: (
        reg.StageResult("regime-shift-gate", True, "ok", 0.0), None))
    code = reg.run_regression_gate(skip_pytest=True)
    out = capsys.readouterr().out
    assert code == 1
    assert "FAIL" in out
    assert "bench-gate" in out
    assert "summary" in out


def test_regression_gate_pass_path(monkeypatch, capsys):
    monkeypatch.setattr(
        reg, "stage_bench",
        lambda: (reg.StageResult("bench-gate", True, "ok", 0.0), None),
    )
    monkeypatch.setattr(reg, "stage_regime_shift", lambda: (
        reg.StageResult("regime-shift-gate", True, "ok", 0.0), None))
    code = reg.run_regression_gate(skip_pytest=True)
    out = capsys.readouterr().out
    assert code == 0
    assert "PASS" in out


def test_thresholds_respect_spec_floors():
    """Thresholds must never be tightened above the spec floors
    (52% mean / 50% seed / 50% post-shift)."""
    assert reg.BENCH_MEAN_FLOOR <= reg.SPEC_MEAN_FLOOR
    assert reg.BENCH_SEED_FLOOR <= reg.SPEC_SEED_FLOOR
    assert reg.SHIFT_POST_FLOOR <= reg.SPEC_SHIFT_FLOOR


def test_thresholds_are_empirically_grounded():
    """Policy as code: thresholds must sit at least 2pp below the measured
    baseline, and never above the spec floors. Covered by live
    measurement in the stage tests above; this pins the spec floors."""
    assert reg.BENCH_MEAN_FLOOR <= reg.SPEC_MEAN_FLOOR
    assert reg.BENCH_SEED_FLOOR <= reg.SPEC_SEED_FLOOR
    assert reg.SHIFT_POST_FLOOR <= reg.SPEC_SHIFT_FLOOR


def test_cli_regression_skip_pytest(capsys):
    """The CLI subcommand must run the gate and mirror its exit code."""
    code = cli_main(["regression", "--skip-pytest"])
    out = capsys.readouterr().out
    assert code == 0
    assert "regression gate summary" in out


def test_cli_regression_full_path_via_subprocess():
    """Full gate through the CLI as a real process (pytest stage included)
    must pass on a healthy checkout and print per-stage summaries.
    Run as a subprocess so the inner pytest stage is not nested inside
    this pytest process; a guard env var stops the inner suite from
    recursing into this test again."""
    import os
    from pathlib import Path

    if os.environ.get("PCBP_REGRESSION_NESTED") == "1":
        pytest.skip("inner regression-gate suite: already running the gate")

    root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, "-m", "pcbp", "regression"],
        cwd=str(root), capture_output=True, text=True,
        env={**os.environ,
             "PCBP_REGRESSION_NESTED": "1",   # inner copy of this test skips
             "PCBP_GOLDEN": "0"},             # golden runs separately anyway
        timeout=8 * 60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "pytest" in proc.stdout
    assert "bench-gate" in proc.stdout
    assert "regime-shift-gate" in proc.stdout
    # stage 1's summary must be meaningful: a "N passed" count, not just
    # progress dots (guards against a doubled -q suppressing the summary)
    assert re.search(r"\d+ passed", proc.stdout), proc.stdout[-2000:]
