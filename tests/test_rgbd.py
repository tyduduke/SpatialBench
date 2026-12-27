"""End-to-end tests exercise real Bash processes, RGB-D images and numerical scoring."""

import csv
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from spatialbench.cli import main
from spatialbench.rgbd.data import Camera, Sequence, pairs, prepare, read_yaml
from spatialbench.rgbd.demo import generate
from spatialbench.rgbd.graph import optimize
from spatialbench.rgbd.monitor import monitor
from spatialbench.rgbd.pipeline import run_benchmark, track_counts
from spatialbench.rgbd.vision import Options, Vision, inverse

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/benchmark.yaml"


def configuration(tmp_path):
    cfg = read_yaml(CONFIG)
    cfg.update(project=str(tmp_path), pool="pool")
    for job in cfg["algorithms"]:
        for k in ("driver", "config"):
            job[k] = str(ROOT / job[k])
    f = tmp_path / "benchmark.yaml"
    f.write_text(yaml.safe_dump(cfg))
    return f


def test_demo_real_drivers(tmp_path):
    path = configuration(tmp_path)
    out, data = run_benchmark(path, demo=True)
    assert out == tmp_path / "results/latest"
    assert list(out.rglob("*.html")) == [out / "report.html"]
    assert len(data["rows"]) == 3
    assert len(list(csv.DictReader((out / "summary.csv").open(encoding="utf-8-sig")))) == 3
    assert json.loads((out / "summary.json").read_text())["config"]["seed"] == 42
    estimates = []
    for row in data["rows"]:
        assert row["status"] == "SUCCESS", row
        assert row["frames"] == row["matched"] == row["common_count"] == 61
        assert row["pairs"] == row["common_pairs"] == 51
        assert row["ate_m"] < 0.1 and row["rpe_m"] < 0.1
        assert row["seconds"] > 0 and row["peak_mib"] > 0 and row["fps"] > 0
        work = out / row["artifacts"]
        assert (work / "runtime.json").is_file()
        assert json.loads((work / "status.json").read_text())["status"] == "SUCCESS"
        estimates.append((work / "trajectory.tum").read_bytes())
        if row["algorithm"] == "keyframe_slam":
            graph = json.loads((work / "driver.json").read_text())["graph"]
            assert graph["loop_edges"] > 0 and graph["optimized"]
            assert graph["landmarks_exported"] > 100
            assert (work / "map.ply").read_text().startswith("ply")
            assert row["online"]["ate_m"] < 0.1
    assert len(set(estimates)) == 3
    html = (out / "report.html").read_bytes()
    (out / "report.html").unlink()
    assert main(["report", str(out)]) == 0
    assert (out / "report.html").read_bytes() == html
    assert not list(out.rglob("groundtruth.txt"))


def test_multiple_sequences_filter_repeat_and_truth_isolation(tmp_path):
    cfg = configuration(tmp_path)
    pool = tmp_path / "pool"
    generate(pool / "a", 21)
    shutil.copytree(pool / "a", pool / "b")
    # Changing the reference must never change a driver's estimate.
    gt = pool / "b/groundtruth.txt"
    arr = np.loadtxt(gt)
    arr[:, 1] *= 2
    np.savetxt(gt, arr, fmt="%.12f")
    out, report = run_benchmark(cfg, algorithm="klt_vo")
    a, b = report["rows"]
    assert a["dataset"] == "a" and b["dataset"] == "b"
    assert a["trajectory_sha256"] == b["trajectory_sha256"]
    assert a["ate_m"] != pytest.approx(b["ate_m"])
    assert len(list(out.rglob("*.html"))) == 1
    assert (
        main(
            [
                "run",
                "--config",
                str(cfg),
                "--dataset",
                "a",
                "--algorithm",
                "orb_vo",
                "--limit",
                "15",
            ]
        )
        == 0
    )
    assert len(list(out.parent.glob("previous-*"))) == 1
    assert json.loads((out / "summary.json").read_text())["rows"][0]["frames"] == 15
    assert main(["run", "--config", str(cfg), "--dataset", "missing"]) == 2
    assert main(["run", "--config", str(cfg), "--algorithm", "invalid"]) == 2


def test_partial_timeout_and_driver_failures(tmp_path):
    path = configuration(tmp_path)
    cfg = read_yaml(path)
    generate(tmp_path / "pool/a", 16)
    job = cfg["algorithms"][0]
    cfg["algorithms"] = []
    for name, cmd in (("bad", "exit 7"), ("empty", "exit 0"), ("timeout", "sleep 10")):
        (tmp_path / f"{name}.sh").write_text(cmd + "\n")
        cfg["algorithms"].append(dict(job, name=name, driver=f"{name}.sh"))
    cfg.update(timeout_s=0.4, repetitions=2)
    path.write_text(yaml.safe_dump(cfg))
    assert main(["run", "--config", str(path)]) == 1
    out = tmp_path / "results/latest"
    rows = json.loads((out / "summary.json").read_text())["rows"]
    assert [r["status"] for r in rows] == ["FAILED", "INVALID_OUTPUT", "TIMEOUT"] * 2
    assert (out / "report.html").is_file()


def test_missing_and_incompatible(tmp_path):
    path = configuration(tmp_path)
    root = tmp_path / "pool/a"
    generate(root, 8)
    cfg = read_yaml(root / "dataset.yaml")
    cfg["format"] = "unsupported"
    (root / "dataset.yaml").write_text(yaml.safe_dump(cfg))
    second = root.parent / "b"
    second.mkdir()
    (second / "dataset.yaml").write_text("name: broken")
    out, report = run_benchmark(path)
    assert [r["status"] for r in report["rows"]] == ["INCOMPATIBLE"] * 3 + ["INVALID_DATASET"] * 3
    assert len(list(out.rglob("*.html"))) == 1


def test_input_view(tmp_path):
    root = tmp_path / "sample"
    generate(root, 11)
    profile = Sequence.model_validate(read_yaml(root / "dataset.yaml"))
    dst = tmp_path / "input"
    meta = prepare(root, profile, dst)
    assert meta["paired"] == 11
    assert {f.name for f in dst.iterdir() if f.suffix != ".png"} == {"camera.json", "frames.csv"}
    assert not any("groundtruth" in f.name for f in dst.iterdir())
    with pytest.raises(ValueError):
        prepare(root, profile, tmp_path / "limit", 2)


def test_sync_and_continuity():
    rgb = [(0,), (9,), (11,), (18,), (22,), (60,)]
    depth = [(10,), (20,)]
    assert pairs(rgb, depth, 2) == [((9,), (10,)), ((18,), (20,))]
    stamps = np.arange(8) * 1_000_000_000
    stats = track_counts(stamps, stamps[[0, 3, 4]])
    assert stats["losses"] == 2
    assert stats["recovery_s"] == 2
    assert stats["recovered"] == 1


def test_graph_anchor_and_closure():
    a, b, c = np.eye(4), np.eye(4), np.eye(4)
    b[0, 3] = 1
    c[0, 3] = 0.1
    fixed, fit = optimize([a, b, c], [(0, 1, b), (1, 2, inverse(b) @ c), (0, 2, a)], 30)
    np.testing.assert_allclose(fixed[0], a)
    assert 0 < fixed[2, 0, 3] < 0.1 and fit["cost"] > 0


def test_pnp_direction():
    camera = Camera.model_validate(read_yaml(ROOT / "configs/freiburg1_desk.yaml")["camera"])
    v = Vision(camera, Options())
    import cv2 as cv

    rng = np.random.default_rng(117)
    xyz = rng.uniform([-1, -1, 2], [1, 1, 4], size=(100, 3))
    pixel, _ = cv.projectPoints(xyz, np.zeros(3), np.array([-0.12, 0.03, 0]), v.K, v.D)
    pixel[:10] = 0
    pose, n = v.solve(xyz, pixel.reshape(-1, 2))
    assert n >= 85
    np.testing.assert_allclose(pose[:3, 3], [0.12, -0.03, 0], atol=1e-5)


def test_monitor(tmp_path):
    info = monitor(["bash", "-c", "echo valid"], tmp_path, os.environ.copy(), 2)
    assert info["returncode"] == 0
    assert (tmp_path / "stdout.log").read_text().strip() == "valid"


def test_bad_calibration():
    c = read_yaml(ROOT / "configs/freiburg1_desk.yaml")["camera"]
    with pytest.raises(ValueError):
        Camera.model_validate(dict(c, depth_scale=0))
    with pytest.raises(ValueError):
        Camera.model_validate(dict(c, fx=None))
    assert Camera.model_validate(c).depth_scale == 5000


def test_blank_frame_is_lost():
    from spatialbench.rgbd.vision import Odometry

    camera = Camera.model_validate(read_yaml(ROOT / "configs/freiburg1_desk.yaml")["camera"])
    v = Vision(camera, Options())
    rgb = np.zeros((480, 640), dtype=np.uint8)
    depth = np.zeros((480, 640), dtype=np.uint16)
    assert Odometry(v, False).step(v.extract(0, rgb, depth)) == (None, 0)
    assert Odometry(v, True).step(v.extract(0, rgb, depth, True)) == (None, 0)
    with pytest.raises(ValueError):
        v.extract(0, rgb, depth[:200])


def test_camera_inversion():
    pose = np.eye(4)
    pose[:3, 3] = [-2.0, 3.0, 1.0]
    pose[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(inverse(pose) @ pose, np.eye(4))
