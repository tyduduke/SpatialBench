"""Optional independent check using evo 1.38.3 on synchronized synthetic poses."""

from pathlib import Path

import numpy as np
from evo.core import metrics, trajectory

import spatialbench as sb


def verify():
    base = Path(__file__).parent
    shared = dict(
        format="tum",
        frame="body",
        clock="simulation",
        scale="metric",
        body_axes="FLU",
        world_axes="FLU",
    )
    truth = sb.load_trajectory(base / "reference.tum", **shared)
    est = sb.load_trajectory(base / "continuous.tum", **shared)

    def path(t):
        return trajectory.PosePath3D(
            positions_xyz=t.positions.copy(),
            orientations_quat_wxyz=t.orientations[:, [3, 0, 1, 2]].copy(),
        )

    for method in ("se3", "sim3"):
        from dataclasses import replace

        trial = (
            est if method == "se3" else replace(est, positions=2 * est.positions, scale="ambiguous")
        )
        cfg = sb.Policy(association="exact", alignment=method, interval="frames", delta=10)
        results = sb.evaluate(trial, truth, cfg)
        g, e = path(truth), path(trial)
        e.align(g, correct_scale=method == "sim3")
        for key, kind in [
            ("translation_m", metrics.PoseRelation.translation_part),
            ("rotation_deg", metrics.PoseRelation.rotation_angle_deg),
        ]:
            for name, metric in [
                ("ate", metrics.APE(kind)),
                ("rpe", metrics.RPE(kind, delta=10, all_pairs=True)),
            ]:
                metric.process_data((g, e))
                actual = np.asarray(results["samples"][name][key])
                np.testing.assert_allclose(actual, metric.error, atol=1e-9, rtol=1e-7)
                print(method, name, key, len(actual), float(np.max(abs(actual - metric.error))))


if __name__ == "__main__":
    verify()
