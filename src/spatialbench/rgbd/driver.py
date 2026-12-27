"""Driver contract: input view with camera.json and frames.csv, parameter file, output folder."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from .data import Camera, read_yaml
from .graph import KeyframeSLAM
from .vision import Odometry, Options, Vision


def write_poses(path, rows, poses):
    with path.open("w", encoding="utf8") as f:
        for i, T in poses.items():
            values = [*T[:3, 3], *Rotation.from_matrix(T[:3, :3]).as_quat()]
            f.write(rows[i]["time"] + " " + " ".join(f"{x:.12f}" for x in values) + "\n")


def run(method, dataset, config, output, seed):
    cv.setNumThreads(1)
    cv.setRNGSeed(seed)
    cv.ocl.setUseOpenCL(False)
    camera = Camera.model_validate_json((dataset / "camera.json").read_bytes())
    opts = Options.model_validate(read_yaml(config))
    vision = Vision(camera, opts)
    flow = method == "klt_vo"
    mapping = method == "keyframe_slam"
    tracker = KeyframeSLAM(vision) if mapping else Odometry(vision, flow)
    output.mkdir(parents=True, exist_ok=True)
    with (dataset / "frames.csv").open() as f:
        rows = list(csv.DictReader(f))
    poses = {}
    times = []
    with (output / "tracking.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "state", "inliers", "ms"])
        for i, row in enumerate(rows):
            start = perf_counter()
            gray = cv.imread(str(dataset / row["rgb"]), cv.IMREAD_GRAYSCALE)
            depth = cv.imread(str(dataset / row["depth"]), cv.IMREAD_UNCHANGED)
            if gray is None or depth is None:
                raise ValueError(f"Cannot read frame {i}")
            frame = vision.extract(i, gray, depth, flow)
            T, n = tracker.step(frame)
            if T is not None:
                poses[i] = T
            times.append((perf_counter() - start) * 1000)
            w.writerow([row["time"], "ok" if T is not None else "lost", n, round(times[-1], 5)])
    info = {
        "method": method,
        "processed": len(rows),
        "poses": len(poses),
        "seed": seed,
        "mean_ms": float(np.mean(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "options": opts.model_dump(),
    }
    if mapping:
        write_poses(output / "online.tum", rows, poses)
        before = perf_counter()
        poses, graph = tracker.finish(poses, output)
        info.update(graph=graph, finish_s=perf_counter() - before)
    write_poses(output / "trajectory.tum", rows, poses)
    (output / "driver.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print(f"{method}: {len(poses)}/{len(rows)} poses")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=["orb_vo", "klt_vo", "keyframe_slam"])
    for field in ("dataset", "config", "output"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
