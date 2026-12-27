"""Opt-in full, real-data integration check. No network access from pytest."""

import os
from pathlib import Path

import pytest

from spatialbench.rgbd.pipeline import run_benchmark


@pytest.mark.skipif(
    os.environ.get("SB_REAL") != "1", reason="set SB_REAL=1 after downloading the sequence"
)
def test_freiburg1_desk(tmp_path):
    cfg = Path(__file__).resolve().parents[1] / "configs/benchmark.yaml"
    out, summary = run_benchmark(cfg, dataset_name="freiburg1_desk", output=tmp_path / "run")
    assert len(summary["rows"]) == 3
    assert list(out.rglob("*.html")) == [out / "report.html"]
    for row in summary["rows"]:
        assert row["status"] in ("SUCCESS", "PARTIAL"), row
        assert row["frames"] == 554
        assert row["common_count"] > 300 and row["common_pairs"] > 200
        assert row["ate_m"] < 0.5 and row["rpe_m"] < 0.3
