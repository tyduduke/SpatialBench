"""Explicit changes of basis and physical sensor calibration."""

import numpy as np
from scipy.spatial.transform import Rotation


def basis(axes):
    vectors = dict(F=[1, 0, 0], L=[0, 1, 0], U=[0, 0, 1], B=[-1, 0, 0], R=[0, -1, 0], D=[0, 0, -1])
    if len(axes) != 3 or any(c not in vectors for c in axes):
        raise ValueError(f"Invalid axes {axes!r}. Use signed directions F/B, L/R, U/D")
    matrix = np.array([vectors[c] for c in axes]).T
    if abs(np.linalg.det(matrix)) < 0.5:
        raise ValueError(f"Axes {axes!r} are not orthogonal")
    return matrix


def checked_rotation(matrix):
    if (
        not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6, rtol=0)
        or abs(np.linalg.det(matrix) - 1) > 1e-6
    ):
        raise ValueError(
            "Invalid KITTI rotation. Expected an orthogonal matrix with determinant +1"
        )
    return Rotation.from_matrix(matrix).as_quat()


def normalize(q, allow=False):
    norm = np.linalg.norm(q, axis=-1)
    bad = abs(norm - 1) > 1e-6
    if not np.isfinite(norm).all() or np.any(abs(norm - 1) > 1e-3) or (bad.any() and not allow):
        idx = np.flatnonzero(~np.isfinite(norm) | bad)[0]
        raise ValueError(
            f"Invalid quaternion norm {norm[idx]} at sample {idx}. Check component values and normalization"
        )
    warnings = []
    if bad.any():
        warnings.append(
            f"Renormalized quaternions (index, raw norm): {[(int(i), float(norm[i])) for i in np.flatnonzero(bad)]}"
        )
    return q / norm[:, None], warnings


def transform(p, q, source):
    world, body = basis(source.world_axes), basis(source.body_axes)
    if np.linalg.det(world) != np.linalg.det(body):
        raise ValueError("World and body axes must have the same handedness")
    r = Rotation.from_quat(q)
    p = p * {"m": 1, "cm": 0.01, "mm": 0.001}[source.unit]
    if source.direction == "body_from_world":
        r = r.inv()
        p = -r.apply(p)
    p = p @ world.T
    r = Rotation.from_matrix(world @ r.as_matrix() @ body.T)
    if ext := source.extrinsic:
        if not source.frame or source.scale != "metric":
            raise ValueError("Calibrated extrinsics require a named metric source frame")
        eq, _ = normalize(np.array([ext.xyzw]))
        p = p + r.apply(ext.translation_m)
        r = r * Rotation.from_quat(eq[0])
    return p, r.as_quat()
