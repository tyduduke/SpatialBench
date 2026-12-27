"""Match on integer clocks. No implicit clock estimation or extrapolation."""

from dataclasses import dataclass, fields

import numpy as np
from scipy.spatial.transform import Rotation

from .model import Policy
from .validation import validate_trajectory


@dataclass(frozen=True)
class Associations:
    est: np.ndarray
    ref: np.ndarray
    right: np.ndarray
    time: np.ndarray | None
    residual_ns: np.ndarray | None
    frame: np.ndarray
    distance: np.ndarray
    segment: np.ndarray
    p: np.ndarray
    q: np.ndarray
    truth_p: np.ndarray
    truth_q: np.ndarray

    def subset(self, mask):
        return Associations(
            *(None if (v := getattr(self, f.name)) is None else v[mask] for f in fields(self))
        )


def nearest(grid, queries):
    """Indices of the closest grid points. Ties go to the earlier sample."""
    hi = np.searchsorted(grid, queries).clip(0, len(grid) - 1)
    lo = (hi - 1).clip(0)
    return np.where(abs(queries - grid[lo]) <= abs(grid[hi] - queries), lo, hi)


def associate_trajectories(estimate, reference, policy=Policy()):
    e, g = estimate, reference
    for t in (e, g):
        validate_trajectory(t)
        if t.metadata.get("axes_unresolved"):
            raise ValueError("Declare world_axes and body_axes for every external input")
    if not e.frame or e.frame != g.frame:
        raise ValueError("Declare matching tracked frames or supply calibrated extrinsics")
    mode = policy.association
    if mode == "frame":
        a, b = e.frame_indices, g.frame_indices
    else:
        if e.timestamps_ns is None or g.timestamps_ns is None:
            raise ValueError("Need timestamps or explicit frame association")
        if not e.clock or not g.clock or (e.clock != g.clock and not policy.offset_ns):
            raise ValueError("Declare a common clock or a known nonzero clock offset")
        a, b = e.timestamps_ns, g.timestamps_ns
        if not -(2**63) <= int(a[0]) + policy.offset_ns <= int(a[-1]) + policy.offset_ns < 2**63:
            raise ValueError("Clock offset overflows int64")
        a = a + policy.offset_ns
    if int(max(a[-1], b[-1])) - int(min(a[0], b[0])) > np.iinfo(np.int64).max:
        raise ValueError("Combined time or index span too large")
    path = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(g.positions, axis=0), axis=1))]
    gap = policy.max_frame_gap if mode == "frame" else policy.max_gap_ns
    sections = np.r_[0, np.cumsum(np.diff(b) > gap)]
    if mode == "interpolate":
        hi = np.searchsorted(b, a).clip(0, len(b) - 1)
        lo = np.where(b[hi] == a, hi, (hi - 1).clip(0))
        idx = np.flatnonzero((a >= b[0]) & (a <= b[-1]) & ((b[hi] - b[lo]) <= gap))
        left, right = lo[idx], hi[idx]
    else:
        j = nearest(b, a)
        keep = abs(b[j] - a) <= (policy.tolerance_ns if mode == "nearest" else 0)
        # For collisions retain the closest estimate, then the earlier one.
        candidates = np.flatnonzero(keep)
        delta = abs(b[j[candidates]] - a[candidates])
        order = np.lexsort((candidates, delta, j[candidates]))
        sorted_idx = candidates[order]
        idx = sorted_idx[np.unique(j[sorted_idx], return_index=True)[1]]
        left = right = j[idx]
    if len(idx) == 0:
        raise ValueError("No matched poses. Check clocks, units, time tolerance and overlap")
    p, q, d = g.positions[left], g.orientations[left], path[left]
    if mode == "interpolate":
        u = (a[idx] - b[left]) / np.maximum(1, b[right] - b[left])
        p = p + u[:, None] * (g.positions[right] - p)
        d = d + u * (path[right] - d)
        rot = Rotation.from_quat(q)
        diff = rot.inv() * Rotation.from_quat(g.orientations[right])
        q = (rot * Rotation.from_rotvec(diff.as_rotvec() * u[:, None])).as_quat()
    timeline = a[idx] if mode == "interpolate" else b[left]
    breaks = (np.diff(timeline) > gap) | (np.diff(a[idx]) > gap) | (np.diff(sections[left]) != 0)
    return Associations(
        idx,
        left,
        right,
        None if mode == "frame" else timeline,
        None if mode == "frame" else a[idx] - timeline,
        g.frame_indices[left],
        d,
        np.r_[0, np.cumsum(breaks)],
        e.positions[idx],
        e.orientations[idx],
        p,
        q,
    )
