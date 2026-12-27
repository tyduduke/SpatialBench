"""RGB-D geometry. All transforms map local camera coordinates to a parent frame."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from pydantic import Field, PositiveFloat, PositiveInt
from scipy.spatial.transform import Rotation

from ..model import Schema


class Options(Schema):
    features: PositiveInt = 1400
    ratio: float = Field(0.78, gt=0, lt=1)
    min_inliers: int = Field(10, ge=6)
    ransac_px: PositiveFloat = 3
    min_depth: PositiveFloat = 0.3
    max_depth: PositiveFloat = 6
    quality: PositiveFloat = 0.012
    min_spacing: PositiveInt = 10
    window: PositiveInt = 21
    fb_px: PositiveFloat = 1
    pyramid_levels: PositiveInt = 3
    keyframe_m: PositiveFloat = 0.11
    keyframe_deg: PositiveFloat = 9
    max_keyframe_interval: PositiveInt = 14
    local_keyframes: PositiveInt = 3
    loop_separation: int = Field(5, ge=2)
    loop_candidates: PositiveInt = 4
    loop_inliers: PositiveInt = 32
    loop_distance_m: PositiveFloat = 0.5
    loop_rotation_deg: PositiveFloat = 25
    graph_iterations: PositiveInt = 25


def inverse(T):
    inv = np.eye(4)
    inv[:3, :3] = T[:3, :3].T
    inv[:3, 3] = -inv[:3, :3] @ T[:3, 3]
    return inv


def apply(T, x):
    return x @ T[:3, :3].T + T[:3, 3]


def angle(T):
    return np.degrees(Rotation.from_matrix(T[:3, :3]).magnitude())


@dataclass
class Frame:
    index: int
    image: np.ndarray
    uv: np.ndarray
    xyz: np.ndarray
    descriptors: np.ndarray | None
    thumb: np.ndarray


class Vision:
    def __init__(self, camera, opts):
        c = camera
        self.c, self.opt = c, opts
        self.K = np.array([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1]], float)
        self.D = np.array(c.distortion, float)
        self.orb = cv.ORB_create(nfeatures=opts.features, fastThreshold=12, edgeThreshold=18)
        self.matcher = cv.BFMatcher(cv.NORM_HAMMING)
        if opts.min_depth >= opts.max_depth:
            raise ValueError("min_depth must be smaller than max_depth")

    def extract(self, index, gray, depth, flow=False):
        opt = self.opt
        if (
            gray.shape != (self.c.height, self.c.width)
            or depth.shape != gray.shape
            or depth.dtype != np.uint16
        ):
            raise ValueError(
                f"Frame {index}: expected registered RGB and uint16 depth matching calibration"
            )
        if flow:
            points = cv.goodFeaturesToTrack(gray, opt.features, opt.quality, opt.min_spacing)
            uv = np.empty((0, 2), np.float32) if points is None else points.reshape(-1, 2)
            desc = None
        else:
            keys, desc = self.orb.detectAndCompute(gray, None)
            uv = np.array([k.pt for k in keys], np.float32).reshape(-1, 2)
        xyz = np.full((len(uv), 3), np.nan)
        if len(uv):
            x, y = np.rint(uv).astype(int).T
            z = depth[y, x].astype(float) / self.c.depth_scale
            good = (z >= opt.min_depth) & (z <= opt.max_depth)
            # Sample registered depth in native pixels; undistort rays, not the depth raster.
            rays = cv.undistortPoints(uv[:, None, :], self.K, self.D).reshape(-1, 2)
            xyz[good] = np.column_stack((rays[good], np.ones(good.sum()))) * z[good, None]
        thumb = cv.resize(gray, (24, 18), interpolation=cv.INTER_AREA).astype(float)
        return Frame(index, gray, uv, xyz, desc, (thumb - thumb.mean()) / (thumb.std() + 1))

    def matches(self, ref, cur):
        if ref.descriptors is None or cur.descriptors is None or len(cur.uv) < 2:
            return []
        pairs = self.matcher.knnMatch(ref.descriptors, cur.descriptors, k=2)
        return [
            (m.queryIdx, m.trainIdx, m.distance)
            for m, n in pairs
            if m.distance < self.opt.ratio * n.distance
            and m.distance < 72
            and np.isfinite(ref.xyz[m.queryIdx, 2])
        ]

    def solve(self, xyz, uv):
        """RANSAC returns current-from-parent. Invert once for parent-from-current."""
        opt = self.opt
        if len(uv) < opt.min_inliers:
            return None, 0
        xyz = np.ascontiguousarray(xyz, dtype=np.float64)
        uv = np.ascontiguousarray(uv, dtype=np.float64)
        try:
            ok, r, t, inside = cv.solvePnPRansac(
                xyz,
                uv,
                self.K,
                self.D,
                iterationsCount=150,
                reprojectionError=opt.ransac_px,
                confidence=0.999,
                flags=cv.SOLVEPNP_EPNP,
            )
            if not ok or inside is None or len(inside) < max(opt.min_inliers, 0.2 * len(xyz)):
                return None, 0
            idx = inside.ravel()
            r, t = cv.solvePnPRefineLM(xyz[idx], uv[idx], self.K, self.D, r, t)
            T = np.eye(4)
            T[:3, :3] = cv.Rodrigues(r)[0]
            T[:3, 3] = t.ravel()
            if not np.isfinite(T).all() or np.mean(apply(T, xyz[idx])[:, 2] > 0) < 0.95:
                return None, 0
            return inverse(T), len(idx)
        except cv.error:
            return None, 0

    def from_map(self, refs, cur):
        """Fuse depth landmarks from the selected keyframes in their shared world."""
        best = {}
        for ref, T in refs:
            for i, j, dist in self.matches(ref, cur):
                if j not in best or dist < best[j][0]:
                    best[j] = (dist, apply(T, ref.xyz[i]))
        return self.solve([p for _, p in best.values()], cur.uv[list(best)])

    def from_flow(self, ref, cur):
        opt = self.opt
        p = ref.uv[np.isfinite(ref.xyz[:, 2])]
        xyz = ref.xyz[np.isfinite(ref.xyz[:, 2])]
        if len(p) < opt.min_inliers:
            return None, 0
        params = {"winSize": (opt.window, opt.window), "maxLevel": opt.pyramid_levels}
        q, ok, _ = cv.calcOpticalFlowPyrLK(ref.image, cur.image, p, None, **params)
        back, rev, _ = cv.calcOpticalFlowPyrLK(cur.image, ref.image, q, None, **params)
        keep = (
            (ok.ravel() == 1) & (rev.ravel() == 1) & (np.linalg.norm(p - back, axis=1) < opt.fb_px)
        )
        keep &= (
            (q[:, 0] >= 0) & (q[:, 0] < self.c.width) & (q[:, 1] >= 0) & (q[:, 1] < self.c.height)
        )
        return self.solve(xyz[keep], q[keep])


class Odometry:
    def __init__(self, vision, flow):
        self.vision, self.flow = vision, flow
        self.last = None
        self.pose = np.eye(4)

    def step(self, frame):
        if self.last is None:
            if np.isfinite(frame.xyz[:, 2]).sum() < self.vision.opt.min_inliers:
                return None, 0
            self.last = frame
            return self.pose, 0
        if self.flow:
            motion, n = self.vision.from_flow(self.last, frame)
        else:
            motion, n = self.vision.from_map([(self.last, np.eye(4))], frame)
        if motion is None or np.linalg.norm(motion[:3, 3]) > 1.0 or angle(motion) > 45:
            return None, 0
        self.pose = self.pose @ motion
        self.last = frame
        return self.pose, n
