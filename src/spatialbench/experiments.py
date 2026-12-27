"""Single-run and suite orchestration. Reports consume saved results only."""

import os
import platform
import sys
from copy import deepcopy
from dataclasses import replace
from functools import reduce
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml

from .alignment import align_trajectories
from .association import associate_trajectories
from .io import load_trajectory
from .metrics import compute_ate, compute_rpe, statistics
from .model import Policy, Suite
from .reporting import save_results
from .tracking import drift, tracking_summary


def environment():
    return dict(
        python=sys.version.split()[0],
        host=platform.platform(),
        machine=platform.machine(),
        packages={
            k: version(k)
            for k in (
                "spatialbench",
                "numpy",
                "scipy",
                "matplotlib",
                "pydantic",
                "PyYAML",
                "Jinja2",
            )
        },
    )


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(k) for k, v in node.value]
        if any(not isinstance(key, str) for key in keys) or len(set(keys)) != len(keys):
            raise ValueError("Manifest requires unique string keys")
        return super().construct_mapping(node, deep)


def read_suite(path):
    with open(path, encoding="utf-8-sig") as f:
        return Suite.model_validate(yaml.load(f, Loader=UniqueLoader))


def _prepare(e, g, policy):
    if g.scale != "metric":
        raise ValueError("Declare the reference scale as metric")
    if e.scale != "metric" and policy.alignment != "sim3":
        raise ValueError("Declare a metric estimate or use Sim(3) with ambiguous scale")
    if policy.alignment == "sim3" and e.scale != "ambiguous":
        raise ValueError("Sim(3) requires an explicitly scale-ambiguous estimate")
    if policy.alignment == "none" and (not g.world or e.world != g.world):
        raise ValueError("Unaligned evaluation requires the same named world frame")
    return associate_trajectories(e, g, policy)


def _scores(matches, policy):
    m, alignment = align_trajectories(matches, policy)
    metrics, samples = {}, {}
    drift_result = None
    warnings = []
    for name in policy.metrics:
        if name == "ate":
            a = b = np.arange(len(m.p))
            trans, rot = compute_ate(m)
        else:
            a, b, trans, rot = compute_rpe(m, policy)
            drift_result = drift(m, a, b, trans, rot)
            if not len(a):
                warnings.append(
                    "RPE unavailable. No valid pair for this interval, tolerance and gap policy."
                )
        samples[name] = dict(
            start=a.tolist(),
            end=b.tolist(),
            translation_m=trans.tolist(),
            rotation_deg=rot.tolist(),
        )
        metrics[name] = {"translation_m": statistics(trans), "rotation_deg": statistics(rot)}
    return dict(
        metrics=metrics,
        drift=drift_result,
        samples=samples,
        alignment=alignment,
        warnings=warnings,
        positions_m=m.p.tolist(),
        orientations_xyzw=m.q.tolist(),
    )


def _source(t):
    return dict(
        frame=t.frame,
        clock=t.clock,
        world=t.world,
        scale=t.scale,
        metadata=t.metadata,
        states=t.states,
        covariance_available=t.covariance is not None,
    )


def _result(e, g, m, policy):
    out = _scores(m, policy)
    warnings = out["warnings"]
    warnings.extend(
        [f"Estimate: {w}" for w in e.warnings] + [f"Reference: {w}" for w in g.warnings]
    )
    used = np.union1d(m.ref, m.right)
    covered = len(used)
    timeline = m.frame if m.time is None else m.time
    axis = (timeline - timeline[0]) / (1 if m.time is None else 1e9)
    gaps = [
        dict(
            after=int(i),
            start=float(axis[i]),
            end=float(axis[i + 1]),
            span=float(axis[i + 1] - axis[i]),
        )
        for i in np.flatnonzero(np.diff(m.segment))
    ]
    coverage = dict(
        estimate_total=len(e),
        reference_total=len(g),
        matches=len(m.p),
        estimate_pct=100 * len(m.p) / len(e),
        reference_used=covered,
        reference_pct=100 * covered / len(g),
        interpolated=int(np.count_nonzero(m.ref != m.right)),
        gap_count=len(gaps),
    )
    if covered < len(g) or len(m.est) < len(e):
        warnings.append(
            "Partial association. Inspect unmatched rows and coverage before comparing errors."
        )
    if gaps:
        warnings.append(
            f"{len(gaps)} gaps exceed the configured limit. RPE pairs cannot cross them."
        )
    if policy.alignment == "sim3":
        warnings.append("A single fitted scale applies to ATE and translational RPE.")
    if policy.association == "interpolate":
        warnings.append(
            "Reference coverage counts interpolation support rows. Residuals refer to query times."
        )
    details = dict(
        estimate_index=m.est.tolist(),
        estimate_frame=e.frame_indices[m.est].tolist(),
        reference_left=m.ref.tolist(),
        reference_right=m.right.tolist(),
        reference_frame=m.frame.tolist(),
        axis=axis.tolist(),
        reference_distance_m=m.distance.tolist(),
        segment=m.segment.tolist(),
    )
    if m.time is not None:
        details.update(timestamp_ns=m.time.tolist(), residual_ns=m.residual_ns.tolist())
    out.update(
        schema_version=1,
        kind="evaluation",
        evaluation=policy.model_dump(mode="json"),
        provenance=environment(),
        estimate=_source(e),
        reference=_source(g),
        coverage=coverage,
        gaps=gaps,
        axis_unit="frames" if m.time is None else "s",
        timing_abs_ns=statistics(abs(m.residual_ns)) if m.time is not None else None,
        excluded=dict(
            estimate=np.setdiff1d(np.arange(len(e)), m.est).tolist(),
            reference=np.setdiff1d(np.arange(len(g)), used).tolist(),
        ),
        association=details,
        reference_positions_m=m.truth_p.tolist(),
        reference_orientations_xyzw=m.truth_q.tolist(),
    )
    return out


def evaluate(estimate, reference, policy=Policy(), *, output=None):
    """Evaluate two canonical trajectories. Optional output must be a new directory."""
    result = _result(estimate, reference, _prepare(estimate, reference, policy), policy)
    if output is not None:
        save_results(result, output)
    return result


def _common(matches, policy):
    def key(m):
        return m.frame if m.time is None else m.time

    common = reduce(np.intersect1d, [key(m) for m in matches])
    if not len(common):
        raise ValueError("No overlapping matched samples")
    subsets = [m.subset(np.isin(key(m), common)) for m in matches]
    # Boundaries from any run must break RPE for every run.
    limit = policy.max_frame_gap if matches[0].time is None else policy.max_gap_ns
    breaks = np.diff(common) > limit
    for m in subsets:
        breaks |= np.diff(m.segment) != 0
    segment = np.r_[0, np.cumsum(breaks)]
    return common, [_scores(replace(m, segment=segment), policy) for m in subsets]


def compare_runs(suite, *, output=None, base="."):
    """Use a shared reference and a single policy for every run in a manifest."""
    if isinstance(suite, (str, Path)):
        base = Path(suite).resolve().parent
        suite = read_suite(suite)
    cfg = suite.model_dump(mode="json")
    policy = suite.evaluation
    gt = load_trajectory(suite.dataset.reference, base=base)
    results = {}
    matches = []
    for run in suite.runs:
        try:
            e = load_trajectory(run.estimate, base=base)
            m = _prepare(e, gt, policy)
            results[run.id] = _result(e, gt, m, policy)
            results[run.id].update(run=run.model_dump(mode="json"), dataset=cfg["dataset"])
            results[run.id]["tracking"] = tracking_summary(
                results[run.id], suite.dataset.reference_is_schedule, run.events
            )
            matches.append(m)
        except (ValueError, OSError) as exc:
            raise ValueError(f"Run {run.id}: {exc}") from exc
    out = dict(
        schema_version=1, kind="comparison", config=cfg, runs=results, warnings=[], common=None
    )
    try:
        keys, scores = _common(matches, policy)
        out["common"] = dict(
            keys=keys.tolist(), count=len(keys), runs=dict(zip(results, scores, strict=True))
        )
        if len(keys) < max(len(m.p) for m in matches):
            out["warnings"].append(
                "Coverage differs. Common scores refit alignment using only shared samples."
            )
    except ValueError as exc:
        out["warnings"].append(f"Common comparison unavailable: {exc}")
    if output is not None:
        replay = deepcopy(cfg)

        def pin(source, meta):
            for key in ("path", "times"):
                if source.get(key):
                    source[key] = os.path.relpath(
                        (Path(base) / source[key]).resolve(), Path(output).resolve()
                    )
                    label = "sha256" if key == "path" else "times_sha256"
                    source[label] = meta[label]

        pin(replay["dataset"]["reference"], gt.metadata)
        for run in replay["runs"]:
            pin(run["estimate"], results[run["id"]]["estimate"]["metadata"])
        out["replay"] = replay
        save_results(out, output)
    return out
