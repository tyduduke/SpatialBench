"""Generate three 120-second estimates and their shared reference at 10 Hz."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

RATE = 10
SECONDS = 120
LOSS = (45 * RATE, 51 * RATE)
RUNS = ("continuous", "partial", "oscillating")


def synthesize(name):
    """Return integer sample numbers, XYZ in meters and scalar-last unit quaternions."""
    frames = np.arange(RATE * SECONDS + 1)
    if name == "partial":
        frames = frames[(frames < LOSS[0]) | (frames >= LOSS[1])]
    t = frames / RATE
    p = np.column_stack((t, 2 * np.sin(0.7 * t), 0.3 * np.cos(t)))
    yaw = np.arctan2(1.4 * np.cos(0.7 * t), 1)
    if name in ("continuous", "partial"):
        rate = 0.025 if name == "continuous" else 0.008
        p[:, 1] += rate * t
        p[:, 2] += rate * np.sin(4 * t)
        yaw += rate * np.sin(t)
    elif name == "oscillating":
        # Deterministic bounded biases without clock jitter or missing poses.
        p[:, 1] += 0.22 * np.sin(2 * np.pi * t / 5)
        p[:, 2] += 0.08 * np.sin(2 * np.pi * t / 3)
        yaw += np.deg2rad(3) * np.sin(2 * np.pi * t / 4)
    elif name != "reference":
        raise ValueError(f"Unknown profile {name}")
    if name != "reference":
        p = Rotation.from_euler("z", 0.4).apply(p) + [1, 2, 0]
        yaw += 0.4
    q = Rotation.from_rotvec(np.column_stack((0 * t, 0 * t, yaw))).as_quat()
    return frames, p, q


def generate(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("reference", *RUNS):
        frames, p, q = synthesize(name)
        distance = np.linalg.norm(np.diff(p, axis=0), axis=1)[np.diff(frames) == 1].sum()
        if distance <= 100:
            raise ValueError(f"{name} only covers {distance:.3f} m")
        with (folder / f"{name}.tum").open("w", encoding="utf8", newline="\n") as f:
            for i, xyz, quat in zip(frames, p, q, strict=True):
                f.write(f"{i / RATE:.1f} " + " ".join(f"{x:.12f}" for x in (*xyz, *quat)) + "\n")
        print(f"{name:12} {len(frames):4} poses  {distance:8.3f} m")


if __name__ == "__main__":
    generate(Path(__file__).parent)
