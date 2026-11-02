"""Golden-state test: a seeded, fixed-length run must stay within a
documented tolerance of a baseline committed to the repo.

Why this exists (NEX-68): the pytest suite pins correctness of mechanics,
but nothing pinned the bot's *learned behavior*. A silent change to
feature engineering, learning-rate handling or trade gating could keep
every unit test green while the bot's actual accuracy quietly moved.
This test re-runs a fixed seeded benchmark + regime-shift run and
compares headline numbers against ``tests/golden_baseline.json``.

Tolerance & drift policy
------------------------
- Accuracy metrics: +-1.0 percentage point (pp) of the committed baseline.
  This is far above float-noise scale (same interpreter+numpy gives
  bit-identical results; determinism is separately asserted) yet tight
  enough that a real behavioral change (any shift >= 1pp) fails the gate.
- Cross-Python-version float drift: online SGD accumulates millions of
  float ops whose summation order can differ across Python/BLAS builds.
  Two guards: (a) the +-1.0pp tolerance absorbs that drift without
  masking real changes, and (b) the strict comparison runs pinned to one
  Python version (3.13, where the baseline was measured) — on other
  versions the test skips (set PCBP_GOLDEN=1 to force-enable).
- Trade counts are integers and deterministic per platform build, but
  can legitimately shift by a bar or two across float layouts, so they
  carry a wider +-3 absolute tolerance.

Regenerating the baseline (deliberate behavior change only):
    pytest tests/test_golden.py::regenerate_golden_baseline
then review the JSON diff — accuracy moves must be explained in the PR.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from pcbp.bench import run_benchmark, run_regime_shift

BASELINE_PATH = Path(__file__).parent / "golden_baseline.json"

ACC_TOL_PP = 1.0   # percentage points
TRADE_TOL = 3      # absolute trades

# The strict golden comparison is pinned to one Python version (the one
# the committed baseline was measured on: 3.13.5 / numpy 2.5.4). On other
# versions it skips instead of flaking on float-summation drift.
GOLDEN_PYTHON = "3.13"


def _golden_enabled() -> bool:
    """Run the strict golden comparison only when explicitly requested
    (CI pins one Python version) or when running under the pinned version
    locally. Export PCBP_GOLDEN=1 to force-enable, 0 to force-disable."""
    forced = os.environ.get("PCBP_GOLDEN")
    if forced is not None:
        return forced == "1"
    return f"{sys.version_info[0]}.{sys.version_info[1]}" == GOLDEN_PYTHON


def _load_baseline() -> dict:
    data = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    assert data.get("schema") == 1, "golden baseline schema drift"
    return data


def _assert_close(actual: float, baseline: float, tol_pp: float, label: str) -> None:
    diff_pp = abs(actual - baseline) * 100.0
    assert diff_pp <= tol_pp, (
        f"{label}: {actual:.4f} vs baseline {baseline:.4f} "
        f"(|{diff_pp:.2f}pp| > {tol_pp}pp tolerance) — learned behavior "
        "changed; if intentional, regenerate tests/golden_baseline.json "
        "(see module docstring) and explain the move in the PR"
    )


@pytest.mark.skipif(not _golden_enabled(), reason=(
    f"strict golden gate pinned to Python {GOLDEN_PYTHON} "
    f"(running {sys.version_info[0]}.{sys.version_info[1]}; "
    "set PCBP_GOLDEN=1 to force)")
)
class TestGoldenState:
    def test_golden_bench_accuracy(self):
        base = _load_baseline()["bench"]
        result = run_benchmark(n_bars=base["bars"], seeds=base["seeds"])
        s = result.seeds[0]

        # determinism anchor on the pinned platform: exact rerun must match
        again = run_benchmark(n_bars=base["bars"], seeds=base["seeds"])
        assert again.seeds[0].directional_accuracy == s.directional_accuracy

        _assert_close(
            s.directional_accuracy, base["directional_accuracy"],
            ACC_TOL_PP, "bench directional accuracy",
        )
        _assert_close(
            s.rolling_accuracy, base["rolling_accuracy"],
            ACC_TOL_PP, "bench rolling accuracy",
        )
        assert abs(s.trades - base["trades"]) <= TRADE_TOL, (
            f"bench trades {s.trades} vs baseline {base['trades']} "
            f"(tolerance +-{TRADE_TOL})"
        )

    def test_golden_regime_shift(self):
        base = _load_baseline()["regime_shift"]
        r = run_regime_shift(
            seed=base["seed"], pre_bars=base["pre_bars"],
            post_bars=base["post_bars"],
        )
        _assert_close(
            r.post_shift_accuracy, base["post_shift_accuracy"],
            ACC_TOL_PP, "regime-shift post-shift accuracy",
        )
        _assert_close(
            r.pre_shift_accuracy, base["pre_shift_accuracy"],
            ACC_TOL_PP, "regime-shift pre-shift accuracy",
        )
        assert abs(r.trades - base["trades"]) <= TRADE_TOL, (
            f"regime-shift trades {r.trades} vs baseline {base['trades']} "
            f"(tolerance +-{TRADE_TOL})"
        )


def test_golden_baseline_file_is_valid_json_with_required_fields():
    """Even when the strict comparison is skipped, the baseline file must
    exist and be well-formed so regeneration never silently rots."""
    base = _load_baseline()
    for key in ("bench", "regime_shift"):
        assert key in base, f"golden baseline missing section: {key}"
    assert base["bench"]["bars"] > 0
    assert 0.0 < base["bench"]["directional_accuracy"] < 1.0
    assert 0.0 < base["regime_shift"]["post_shift_accuracy"] < 1.0


def regenerate_golden_baseline() -> Path:
    """Helper (not auto-run): rewrite tests/golden_baseline.json from the
    current pinned seeds. Run via:
        pytest tests/test_golden.py::regenerate_golden_baseline
    It writes a fresh baseline; always review the diff before committing.
    """
    bench = run_benchmark(n_bars=2000, seeds=[11]).seeds[0]
    shift = run_regime_shift(seed=7, pre_bars=1000, post_bars=1000)
    payload = {
        "_comment": (
            "Golden-state baseline for PCBP regression gate. Measured on "
            "the pinned platform (Python 3.13, see tests/test_golden.py "
            "GOLDEN_PYTHON); the pinned runs are deterministic "
            "(same interpreter + numpy => bit-identical). Regenerate "
            "deliberately via tests/test_golden.py::regenerate_golden_baseline "
            "and review the diff before committing — this file pins the "
            "bot's learned behavior. Tolerance: +-1.0pp accuracy, +-3 trades."
        ),
        "schema": 1,
        "bench": {
            "seeds": [11], "bars": 2000,
            "directional_accuracy": round(bench.directional_accuracy, 4),
            "rolling_accuracy": round(bench.rolling_accuracy, 4),
            "trades": bench.trades,
        },
        "regime_shift": {
            "seed": 7, "pre_bars": 1000, "post_bars": 1000,
            "pre_shift_accuracy": round(shift.pre_shift_accuracy, 4),
            "post_shift_accuracy": round(shift.post_shift_accuracy, 4),
            "post_shift_rolling_min": round(shift.post_shift_rolling_min, 4),
            "trades": shift.trades,
        },
    }
    BASELINE_PATH.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return BASELINE_PATH


if __name__ == "__main__":  # pragma: no cover — manual regeneration path
    print(f"wrote {regenerate_golden_baseline()}")
