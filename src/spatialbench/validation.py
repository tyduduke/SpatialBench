import numpy as np

from .model import Trajectory


def validate_trajectory(t: Trajectory):
    n = len(t)
    if not n:
        raise ValueError("Empty trajectory")
    for name, arr, width in (("positions", t.positions, 3), ("orientations", t.orientations, 4)):
        if arr.shape != (n, width) or not np.isfinite(arr).all():
            raise ValueError(f"Expected {n} finite {name} of width {width}")
    if np.any(abs(np.linalg.norm(t.orientations, axis=1) - 1) > 1e-6):
        raise ValueError("Non-unit quaternion in canonical trajectory")
    if t.frame_indices is None:
        raise ValueError("Expected original frame indices")
    for name, arr in (("frame indices", t.frame_indices), ("timestamps", t.timestamps_ns)):
        if arr is None:
            continue
        if arr.shape != (n,) or arr.dtype != np.int64:
            raise ValueError(f"Expected {n} int64 {name}")
        bad = np.flatnonzero(arr[1:] <= arr[:-1])
        if len(bad):
            raise ValueError(
                f"Duplicate or out-of-order {name} at samples {bad[0]} and {bad[0] + 1}"
            )
        if int(arr[-1]) - int(arr[0]) > np.iinfo(np.int64).max:
            raise ValueError(f"Unsupported {name} span")
    if t.states is not None and len(t.states) != n:
        raise ValueError("Tracking state count mismatch")
    if t.covariance is not None and (
        t.covariance.shape != (n, 6, 6) or not np.isfinite(t.covariance).all()
    ):
        raise ValueError("Expected finite 6x6 covariance per sample")
    return list(t.warnings)
