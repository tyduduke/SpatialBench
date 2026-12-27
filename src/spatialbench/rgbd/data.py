"""Adapt registered RGB-D streams to a driver-only directory. Keep truth separate."""

import argparse
import csv
import hashlib
import os
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from pydantic import NonNegativeInt, PositiveFloat, PositiveInt

from ..association import nearest
from ..experiments import UniqueLoader
from ..io import checksum, lines, ns
from ..model import Name, Schema


class Camera(Schema):
    width: PositiveInt
    height: PositiveInt
    fx: PositiveFloat
    fy: PositiveFloat
    cx: float
    cy: float
    distortion: tuple[float, float, float, float, float]
    depth_scale: PositiveFloat


class Sequence(Schema):
    name: Name
    format: Name
    source: Name
    archive_sha256: str | None = None
    camera: Camera
    rgb: Name = "rgb.txt"
    depth: Name = "depth.txt"
    ground_truth: Name = "groundtruth.txt"
    world_axes: str = "FLU"
    body_axes: str = "RDF"
    pair_tolerance_ns: NonNegativeInt = 20_000_000


def read_yaml(path):
    return yaml.load(Path(path).read_text(encoding="utf8"), Loader=UniqueLoader)


def unpack(archive):
    profile = Path("configs/freiburg1_desk.yaml")
    cfg = Sequence.model_validate(read_yaml(profile))
    if checksum(archive) != cfg.archive_sha256:
        raise ValueError(f"Wrong SHA-256. Check or move {archive} before downloading again.")
    dest = Path("data/datasets") / cfg.name
    if dest.exists():
        if (dest / "dataset.yaml").is_file() and (dest / "groundtruth.txt").is_file():
            print(f"Already present: {dest}")
            return
        raise FileExistsError(f"Incomplete dataset, move aside first: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp, tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if member.isfile() and not member.issym() and not member.islnk():
                tar.extract(member, tmp, filter="data")
        raw = Path(tmp) / "rgbd_dataset_freiburg1_desk"
        for item in ("rgb", "depth", "rgb.txt", "depth.txt", "groundtruth.txt"):
            if not (raw / item).exists():
                raise ValueError(f"Archive missing {item}")
        shutil.copyfile(profile, raw / "dataset.yaml")
        raw.rename(dest)
    print("Dataset ready:", dest)


def inside(root, filename):
    file = (root / filename).resolve(strict=True)
    if not file.is_relative_to(root.resolve()) or not file.is_file():
        raise ValueError(f"Not a file inside dataset: {filename}")
    return file


def index(path):
    rows = []
    for number, line in lines(path):
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            raise ValueError(f"Invalid index {path}:{number}")
        stamp = ns(fields[0])
        if rows and stamp <= rows[-1][0]:
            raise ValueError(f"Timestamps must strictly increase at {path}:{number}")
        rows.append((stamp, fields[0], fields[1]))
    if not rows:
        raise ValueError(f"Empty index {path}")
    return rows


def pairs(rgb, depth, tolerance):
    # Each RGB row proposes the nearest depth. Collisions prefer minimum residual, then earlier RGB.
    a = np.array([r[0] for r in rgb], np.int64)
    b = np.array([r[0] for r in depth], np.int64)
    chosen = {}
    for i, j in enumerate(nearest(b, a)):
        error = abs(int(a[i]) - int(b[j]))
        if error <= tolerance and (j not in chosen or error < chosen[j][0]):
            chosen[j] = (error, i)
    return [(rgb[i], depth[j]) for j, (_, i) in sorted(chosen.items())]


def prepare(root, cfg, target, limit=0):
    rgb = index(inside(root, cfg.rgb))
    depth = index(inside(root, cfg.depth))
    paired = pairs(rgb, depth, cfg.pair_tolerance_ns)
    if limit:
        paired = paired[:limit]
    if len(paired) < 3:
        raise ValueError("Need at least 3 synchronized RGB-D pairs")
    target.mkdir(parents=True, exist_ok=True)
    (target / "camera.json").write_text(cfg.camera.model_dump_json(), encoding="utf8")
    digest = hashlib.sha256(cfg.camera.model_dump_json().encode())
    with (target / "frames.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "rgb", "depth", "depth_time"])
        for i, (a, b) in enumerate(paired):
            files = []
            for label, row in (("rgb", a), ("depth", b)):
                src = inside(root, row[2])
                if src.suffix.lower() != ".png":
                    raise ValueError(f"Expected a PNG: {src.name}")
                name = f"{label}-{i:06}.png"
                try:
                    os.link(src, target / name)
                except OSError:
                    shutil.copyfile(src, target / name)
                files.append(name)
                digest.update(f"{row[0]} {checksum(src)}\n".encode())
            w.writerow([a[1], *files, b[1]])
    return {
        "rgb_rows": len(rgb),
        "depth_rows": len(depth),
        "paired": len(paired),
        "duration_s": (paired[-1][0][0] - paired[0][0][0]) / 1e9,
        "sensor_sha256": digest.hexdigest(),
        "max_skew_ms": max(abs(a[0] - b[0]) for a, b in paired) / 1e6,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("unpack").add_argument("archive", type=Path)
    prep = sub.add_parser("prepare")
    prep.add_argument("root", type=Path)
    prep.add_argument("target", type=Path)
    a = parser.parse_args()
    if a.cmd == "unpack":
        unpack(a.archive)
    else:
        if a.target.exists():
            raise SystemExit("Choose a fresh input directory")
        print(
            prepare(a.root, Sequence.model_validate(read_yaml(a.root / "dataset.yaml")), a.target)
        )
