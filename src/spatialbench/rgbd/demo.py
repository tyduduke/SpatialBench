"""Offline RGB-D fixture: ray intersections with textured planes in camera coordinates."""

from pathlib import Path

import cv2 as cv
import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def generate(root: Path, frames=61):
    root.mkdir(parents=True, exist_ok=False)
    for key in ("rgb", "depth"):
        (root / key).mkdir()
    width, height = 320, 240
    fx = fy = 270.0
    cx, cy = 159.5, 119.5
    camera = dict(
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        depth_scale=5000.0,
        distortion=[0.0] * 5,
    )
    cfg = dict(
        name="synthetic_loop",
        format="tum_rgbd",
        source="SpatialBench deterministic ray-plane fixture",
        camera=camera,
        rgb="rgb.txt",
        depth="depth.txt",
        ground_truth="groundtruth.txt",
        world_axes="RDF",
        body_axes="RDF",
        pair_tolerance_ns=20_000_000,
    )
    (root / "dataset.yaml").write_text(yaml.safe_dump(cfg))
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    rays = np.stack(((x - cx) / fx, (y - cy) / fy, np.ones_like(x)), axis=-1)
    rng = np.random.default_rng(42)
    textures = []
    for _ in range(3):
        tiles = rng.integers(5, 251, (350, 350, 3), dtype=np.uint8)
        tex = cv.resize(tiles, (1400, 1400), interpolation=cv.INTER_NEAREST)
        textures.append(cv.GaussianBlur(tex, (5, 5), 1.0))
    truth = []
    for i in range(frames):
        t = i / 10
        phi = i * 2 * np.pi / (frames - 1)
        origin = np.array([0.34 * np.sin(phi), 0.13 * (1 - np.cos(phi)), 0.05 * np.sin(2 * phi)])
        r = Rotation.from_euler("yx", [0.06 * np.sin(phi), 0.04 * np.cos(phi)])
        direction = rays @ r.as_matrix().astype(np.float32).T
        rgb = np.zeros((height, width, 3), np.uint8)
        depth = np.zeros((height, width), np.uint16)
        for k, z in enumerate((3.4, 2.45, 1.95)):
            d = ((z - origin[2]) / direction[:, :, 2]).astype(np.float32)
            u = origin[0] + d * direction[:, :, 0]
            v = origin[1] + d * direction[:, :, 1]
            if k == 0:
                mask = np.ones_like(d, dtype=bool)
            elif k == 1:
                mask = (abs(u + 0.52) < 0.36) & (abs(v - 0.18) < 0.42)
            else:
                mask = (abs(u - 0.52) < 0.27) & (abs(v + 0.09) < 0.28)
            tex = cv.remap(
                textures[k],
                (700 + u * 260).astype(np.float32),
                (700 + v * 260).astype(np.float32),
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REFLECT,
            )
            rgb[mask] = tex[mask]
            depth[mask] = np.round(d[mask] * 5000).astype(np.uint16)
        for key, image in (("rgb", rgb), ("depth", depth)):
            if not cv.imwrite(str(root / key / f"{i:04}.png"), image):
                raise OSError("Could not write synthetic images")
        truth.append(f"{t:.1f} " + " ".join(f"{n:.12f}" for n in (*origin, *r.as_quat())))
    (root / "groundtruth.txt").write_text("\n".join(truth) + "\n")
    for key in ("rgb", "depth"):
        (root / f"{key}.txt").write_text(
            "".join(f"{i / 10:.1f} {key}/{i:04}.png\n" for i in range(frames))
        )
