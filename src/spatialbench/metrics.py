"""Pure metrics on synchronized, aligned observations."""

import numpy as np
from scipy.spatial.transform import Rotation

from .association import nearest
from .model import Policy


def statistics(values):
    x = np.asarray(values, float)
    if not x.size:
        return {"count": 0}
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite metric sample")
    median, p90, p95, p99 = np.percentile(x, [50, 90, 95, 99], method="linear")
    return dict(
        count=int(x.size),
        rmse=float(np.sqrt(np.mean(x * x))),
        mean=float(x.mean()),
        median=float(median),
        std=float(x.std()),
        min=float(x.min()),
        max=float(x.max()),
        p90=float(p90),
        p95=float(p95),
        p99=float(p99),
    )


def compute_ate(m):
    angle = (Rotation.from_quat(m.truth_q).inv() * Rotation.from_quat(m.q)).magnitude()
    return np.linalg.norm(m.p - m.truth_p, axis=1), np.degrees(angle)


def rpe_pairs(m, policy: Policy):
    if policy.interval == "frames":
        if policy.association == "interpolate":
            raise ValueError("Choose time or distance RPE for interpolated associations")
        grid, step, tol = m.frame - m.frame[0], int(policy.delta), 0
    elif policy.interval == "seconds":
        if m.time is None:
            raise ValueError("Use frames or meters for frame-only evaluation")
        grid, step, tol = (
            m.time - m.time[0],
            round(policy.delta * 1e9),
            round(policy.endpoint_tolerance * 1e9),
        )
        if step < 1:
            raise ValueError("Time delta must be at least one nanosecond")
    else:
        grid, step, tol = m.distance, policy.delta, policy.endpoint_tolerance
    if step > float(grid[-1] - grid[0]) + tol:
        return np.array([], int), np.array([], int)
    start = np.arange(len(grid) - 1)
    if grid.dtype.kind == "i":
        start = start[grid[start] <= np.iinfo(np.int64).max - step]
    target = grid[start] + step
    end = nearest(grid, target)
    keep = (end > start) & (abs(grid[end] - target) <= tol) & (m.segment[start] == m.segment[end])
    return start[keep], end[keep]


def compute_rpe(m, policy=Policy(), *, pairs=None):
    i, j = rpe_pairs(m, policy) if pairs is None else pairs
    if not i.size:
        return i, j, np.array([], float), np.array([], float)

    def motion(p, q):
        local = Rotation.from_quat(q[i]).inv()
        return local.apply(p[j] - p[i]), local * Rotation.from_quat(q[j])

    dp, dr = motion(m.p, m.q)
    gp, gr = motion(m.truth_p, m.truth_q)
    # The omitted left rotation by gr.inv() preserves the Euclidean norm.
    return i, j, np.linalg.norm(dp - gp, axis=1), np.degrees((gr.inv() * dr).magnitude())
