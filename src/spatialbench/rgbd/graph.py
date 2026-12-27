"""Sparse keyframe map with geometrically verified loop edges and anchored SE(3) optimization."""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from .vision import angle, apply, inverse


def optimize(initial, edges, iterations):
    # A node stores its world translation and rotation vector. The first pose is fixed.
    poses = np.array(initial)
    nodes = np.column_stack((poses[:, :3, 3], Rotation.from_matrix(poses[:, :3, :3]).as_rotvec()))
    a, b, M = zip(*edges, strict=True)
    a, b, M = np.asarray(a), np.asarray(b), np.asarray(M)
    sparsity = lil_matrix((6 * len(a), 6 * (len(poses) - 1)), dtype=int)
    for k, (i, j, _) in enumerate(edges):
        for n in (i, j):
            if n > 0:
                sparsity[6 * k : 6 * k + 6, 6 * (n - 1) : 6 * n] = 1

    def residual(x):
        v = np.vstack((nodes[0], x.reshape(-1, 6)))
        R = Rotation.from_rotvec(v[:, 3:]).as_matrix()
        inv_R = R[a].transpose(0, 2, 1)
        dr = M[:, :3, :3].transpose(0, 2, 1) @ inv_R @ R[b]
        dt = np.einsum("nij,nj->ni", inv_R, v[b, :3] - v[a, :3]) - M[:, :3, 3]
        return np.column_stack((dt / 0.03, Rotation.from_matrix(dr).as_rotvec() / 0.04)).ravel()

    fit = least_squares(
        residual,
        nodes[1:].ravel(),
        jac_sparsity=sparsity.tocsr(),
        loss="soft_l1",
        max_nfev=iterations,
    )
    v = fit.x.reshape(-1, 6)
    poses[1:, :3, 3] = v[:, :3]
    poses[1:, :3, :3] = Rotation.from_rotvec(v[:, 3:]).as_matrix()
    return poses, {"evaluations": fit.nfev, "converged": bool(fit.success), "cost": float(fit.cost)}


class KeyframeSLAM:
    def __init__(self, vision):
        self.v = vision
        self.o = vision.opt
        self.keys = []
        self.edges = []
        self.loops = 0
        self.anchors = {}
        self.last = None
        self.pose = np.eye(4)
        self.relocalized = 0

    def candidates(self, frame, end):
        old = range(max(0, end))
        return sorted(old, key=lambda k: np.mean((self.keys[k][0].thumb - frame.thumb) ** 2))[
            : self.o.loop_candidates
        ]

    def step(self, frame):
        o = self.o
        pose = np.eye(4)
        count = 0
        relocalized = False
        if not self.keys:
            if np.isfinite(frame.xyz[:, 2]).sum() < o.min_inliers:
                return None, 0
            create = True
        else:
            pose, count = self.v.from_map(self.keys[-o.local_keyframes :], frame)
            if pose is None:
                # Short-baseline fallback between two accepted observations.
                pose, count = self.v.from_map([(self.last, self.pose)], frame)
            if pose is None or np.linalg.norm(pose[:3, 3] - self.pose[:3, 3]) > 1:
                pose = None
                for i in self.candidates(frame, len(self.keys)):
                    cand, n = self.v.from_map([self.keys[i]], frame)
                    if cand is not None and n >= o.loop_inliers:
                        pose, count = cand, n
                        relocalized = True
                        self.relocalized += 1
                        break
            if pose is None:
                return None, 0
            prev, ref = self.keys[-1]
            delta = inverse(ref) @ pose
            create = (
                np.linalg.norm(delta[:3, 3]) >= o.keyframe_m
                or angle(delta) >= o.keyframe_deg
                or frame.index - prev.index >= o.max_keyframe_interval
                or relocalized
            )
        if create:
            k = len(self.keys)
            if k:
                self.edges.append((k - 1, k, delta))
            # Require both temporal separation and an independent PnP estimate.
            for i in self.candidates(frame, k - o.loop_separation + 1):
                old, world = self.keys[i]
                relative, n = self.v.from_map([(old, np.eye(4))], frame)
                if relative is None or n < o.loop_inliers:
                    continue
                mismatch = inverse(pose) @ world @ relative
                if (
                    np.linalg.norm(relative[:3, 3]) <= o.loop_distance_m
                    and angle(relative) <= o.loop_rotation_deg
                    and np.linalg.norm(mismatch[:3, 3]) < 0.75
                    and angle(mismatch) < 30
                ):
                    self.edges.append((i, k, relative))
                    self.loops += 1
                    break
            self.keys.append((frame, pose))
        self.anchors[frame.index] = len(self.keys) - 1
        self.last, self.pose = frame, pose
        return pose, count

    def finish(self, online, output):
        initial = [p for _, p in self.keys]
        info = {
            "keyframes": len(self.keys),
            "loop_edges": self.loops,
            "map_relocalizations": self.relocalized,
            "optimized": bool(self.loops),
        }
        if self.loops:
            final, fit = optimize(initial, self.edges, self.o.graph_iterations)
            info.update(fit)
        else:
            final = initial
        corrected = {}
        for index, T in online.items():
            k = self.anchors[index]
            corrected[index] = final[k] @ inverse(initial[k]) @ T
        points = []
        for (key, _), T in zip(self.keys, final, strict=True):
            points.append(apply(T, key.xyz[np.isfinite(key.xyz[:, 2])]))
        cloud = np.vstack(points) if points else np.empty((0, 3))
        if len(cloud):
            _, idx = np.unique(np.floor(cloud / 0.02).astype(int), axis=0, return_index=True)
            cloud = cloud[idx]
        info["landmarks_exported"] = len(cloud)
        header = f"ply\nformat ascii 1.0\nelement vertex {len(cloud)}\nproperty float x\nproperty float y\nproperty float z\nend_header"
        np.savetxt(output / "map.ply", cloud, header=header, comments="", fmt="%.6f")
        return corrected, info
