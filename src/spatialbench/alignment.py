"""Least-squares positional alignment with a proper rotation."""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from .model import Policy


def align_trajectories(matches, policy=Policy()):
    mode = policy.alignment
    count = policy.fit_first or len(matches.p)
    x, y = matches.p[:count], matches.truth_p[:count]
    scale = 1.0
    rotation = Rotation.identity()
    t = np.zeros(3)
    singular = None
    if mode == "origin":
        rotation = Rotation.from_quat(matches.truth_q[0]) * Rotation.from_quat(matches.q[0]).inv()
        t = y[0] - rotation.apply(x[0])
        count = 1
    elif mode in ("se3", "sim3"):
        if count < 3 or len(x) != count:
            raise ValueError(
                "Need at least three non-collinear matches and enough samples for fit_first"
            )
        X, Y = x - x.mean(0), y - y.mean(0)
        u, s, vt = np.linalg.svd(Y.T @ X)
        if s[1] <= 1e-10 * s[0]:
            raise ValueError(
                "Degenerate alignment. Need non-collinear motion or choose origin/none"
            )
        singular = s.tolist()
        signs = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
        rotation = Rotation.from_matrix((u * signs) @ vt)
        if mode == "sim3":
            scale = float((s @ signs) / np.sum(X * X))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid similarity scale")
        t = y.mean(0) - scale * rotation.apply(x.mean(0))
    else:
        count = 0
    p = scale * rotation.apply(matches.p) + t
    q = (rotation * Rotation.from_quat(matches.q)).as_quat()
    diagnostics = dict(
        method=mode,
        scale=scale,
        rotation_xyzw=rotation.as_quat().tolist(),
        translation_m=t.tolist(),
        fit_count=count,
        singular_values=singular,
        fit_rmse_m=float(np.sqrt(np.mean(np.sum((p[:count] - y) ** 2, axis=1)))) if count else None,
    )
    return replace(matches, p=p, q=q), diagnostics
