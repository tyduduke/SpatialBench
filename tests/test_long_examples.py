"""Independent checks on the actual files, without importing the evaluation engine."""

import runpy
from pathlib import Path

import numpy as np
import pytest
import yaml

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CONFIG = yaml.safe_load((EXAMPLES / "benchmark.yaml").read_text(encoding="utf8"))
NAMES = ["continuous", "partial", "oscillating"]


def test_exactly_three_estimates():
    assert [run["id"] for run in CONFIG["runs"]] == NAMES
    assert [run["estimate"]["path"] for run in CONFIG["runs"]] == [name + ".tum" for name in NAMES]
    assert CONFIG["dataset"]["reference"]["path"] == "reference.tum"
    assert CONFIG["dataset"]["sensors"]["rate_hz"] == 10
    assert CONFIG["evaluation"]["max_gap_ns"] == 300_000_000


@pytest.mark.parametrize(
    ("name", "n", "expected_m"),
    [
        ("reference", 1201, 167.827),
        ("continuous", 1201, 168.080),
        ("partial", 1141, 159.138),
        ("oscillating", 1201, 169.355),
    ],
)
def test_valid_distance(name, n, expected_m):
    data = np.loadtxt(EXAMPLES / f"{name}.tum")
    assert data.shape == (n, 8)
    assert np.isfinite(data).all()
    np.testing.assert_allclose(np.linalg.norm(data[:, 4:], axis=1), 1, rtol=0, atol=2e-12)
    ticks = np.arange(1201)
    if name == "partial":
        ticks = ticks[(ticks < 450) | (ticks >= 510)]
    np.testing.assert_allclose(data[:, 0], ticks / 10, atol=1e-12, rtol=0)
    continuous = np.diff(ticks) == 1
    steps = np.linalg.norm(np.diff(data[:, 1:4], axis=0), axis=1)
    length = steps[continuous].sum()
    assert length > 100
    assert length == pytest.approx(expected_m, abs=0.001)
    if name == "partial":
        assert (~continuous).sum() == 1
        assert steps.sum() > length + 6


def test_regeneration(tmp_path):
    generator = runpy.run_path(str(EXAMPLES / "generate.py"))
    generator["generate"](tmp_path)
    for name in ["reference", *NAMES]:
        orig = np.loadtxt(EXAMPLES / f"{name}.tum")
        new = np.loadtxt(tmp_path / f"{name}.tum")
        np.testing.assert_allclose(orig, new, atol=2e-11, rtol=0)
    generator["generate"](tmp_path)
    assert len(list(tmp_path.glob("*.tum"))) == 4


def test_periodic_profile():
    truth = np.loadtxt(EXAMPLES / "reference.tum")
    estimate = np.loadtxt(EXAMPLES / "oscillating.tum")
    t = truth[:, 0]
    c, s = np.cos(0.4), np.sin(0.4)
    restored = (estimate[:, 1:4] - [1, 2, 0]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    diff = restored - truth[:, 1:4]
    np.testing.assert_allclose(diff[:, 0], 0, atol=3e-12)
    np.testing.assert_allclose(diff[:, 1], 0.22 * np.sin(2 * np.pi * t / 5), atol=3e-12)
    np.testing.assert_allclose(diff[:, 2], 0.08 * np.sin(2 * np.pi * t / 3), atol=3e-12)
    yaw = 2 * (np.arctan2(estimate[:, 6], estimate[:, 7]) - np.arctan2(truth[:, 6], truth[:, 7]))
    np.testing.assert_allclose(yaw - 0.4, np.deg2rad(3) * np.sin(2 * np.pi * t / 4), atol=5e-12)
