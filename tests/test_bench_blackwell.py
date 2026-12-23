"""CPU-only checks for the offline Blackwell benchmark CLI."""

import math
import sys

import pytest

from yukivla import bench_blackwell as bench


def test_percentiles_interpolate_without_mutating_input():
    samples = [30, 10, 20, 0]
    assert bench.percentiles(samples) == pytest.approx(
        {"p50": 15, "p95": 28.5, "p99": 29.7, "max": 30}
    )
    assert samples == [30, 10, 20, 0]
    assert set(bench.percentiles([7]).values()) == {7}


@pytest.mark.parametrize("samples", [[], [math.nan], [1, math.inf], [-math.inf]])
def test_percentiles_reject_invalid_samples(samples):
    with pytest.raises(ValueError, match="finite"):
        bench.percentiles(samples)


@pytest.mark.parametrize(
    "full,cached,expected",
    [
        (97, 60, "end_to_end_vla"),
        (97.01, 97, "cached_vit_vla"),
        (98, None, "dual_rate_hierarchical"),
        (110, 97.01, "dual_rate_hierarchical"),
        (-1, math.nan, "dual_rate_hierarchical"),
    ],
)
def test_gate_includes_capture_and_prefers_full(full, cached, expected):
    assert bench.verdict(full, cached) == expected


def test_custom_budget():
    assert bench.verdict(90, 80, capture_ms=20, budget_ms=100) == "cached_vit_vla"


def test_report_json():
    assert bench.report_json({"模型": "Qwen"}) == '{\n  "模型": "Qwen"\n}\n'
    with pytest.raises(ValueError):
        bench.report_json({"ms": math.nan})


def test_cli_without_torch(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torch", None)
    output = tmp_path / "probe.json"
    with pytest.raises(SystemExit, match=r"Install torch in \.venv-gpu"):
        bench.main(["--probe-gpu", "--output", str(output)])
    assert not output.exists()
