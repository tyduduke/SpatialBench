"""Trajectory readers. Parse times from decimal strings before any float conversion."""

import csv
import hashlib
import json
from decimal import Decimal, DecimalException, localcontext
from pathlib import Path
from typing import get_args

import numpy as np

from .geometry import checked_rotation, normalize, transform
from .model import Format, Source, Trajectory
from .validation import validate_trajectory

FORMATS = get_args(Format)
COLUMNS = [
    "frame_index",
    "timestamp_ns",
    "x",
    "y",
    "z",
    "qx",
    "qy",
    "qz",
    "qw",
    "state",
    "covariance",
]
CONVENTION = "spatialbench/1 FLU world_from_body xyzw ns m-or-ambiguous"


def checksum(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ns(token, factor=1_000_000_000):
    with localcontext() as ctx:
        ctx.prec = max(28, len(str(token)) + 10)
        t = Decimal(str(token)) * factor
    if not t.is_finite() or t != t.to_integral_value() or not -(2**63) <= t < 2**63:
        raise ValueError(f"Expected an exact int64 nanosecond timestamp, got {token}")
    return int(t)


def lines(path):
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            raw = line.partition("#")[0].strip()
            if raw:
                yield i, raw


def _external(src, path, base):
    p, q, t, ids, quality = [], [], [], [], []
    fmt = src.format
    widths = {
        "tum": {8},
        "kitti": {12},
        "euroc": {8, 17},
        "orbslam3-euroc": {8},
        "openvins": {8, 20},
        "rtabmap": {8, 9},
    }
    if src.times and fmt != "kitti":
        raise ValueError("Only kitti accepts a separate times file")
    width = None
    for line, raw in lines(path):
        try:
            fields = raw.split(",") if fmt == "euroc" else raw.split()
            if len(fields) not in widths[fmt] or (width and width != len(fields)):
                raise ValueError(
                    f"{fmt} requires a consistent column count in {sorted(widths[fmt])}"
                )
            width = len(fields)
            ids.append(int(fields[8]) if fmt == "rtabmap" and width == 9 else len(ids))
            if fmt == "kitti":
                matrix = np.asarray(fields, float).reshape(3, 4)
                p.append(matrix[:, 3])
                q.append(checked_rotation(matrix[:, :3]))
                continue
            t.append(ns(fields[0], 1 if fmt in ("euroc", "orbslam3-euroc") else 10**9))
            values = np.asarray(fields[1:], float)
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite pose or state value")
            p.append(values[:3])
            q.append(values[[4, 5, 6, 3]] if fmt == "euroc" else values[3:7])
            if width > 9:
                quality.append(values[7:].tolist())
        except (ValueError, DecimalException, OverflowError) as e:
            raise ValueError(f"{path}:{line}: {e}") from e
    if not p:
        raise ValueError(f"{path}: Empty trajectory")
    meta = {"source": src.model_dump(mode="json"), "sha256": checksum(path)}
    if quality:
        meta["source_extra_columns"] = quality
    if src.times:
        tp = base / src.times
        t = [ns(row) for _, row in lines(tp)]
        if len(t) != len(p):
            raise ValueError(f"{tp}: timestamp count must equal pose count")
        meta["times_sha256"] = checksum(tp)
    q, w = normalize(np.asarray(q), src.renormalize)
    if src.world_axes is None and src.body_axes is None and not src.extrinsic:
        w.append(
            "Axes undeclared. Structural inspection only. Supply world_axes and body_axes before evaluation or conversion."
        )
        meta["axes_unresolved"] = True
        p = np.asarray(p)
    elif not src.world_axes or not src.body_axes:
        raise ValueError("Supply both world_axes and body_axes")
    else:
        p, q = transform(np.asarray(p), q, src)
    frame = src.extrinsic.target if src.extrinsic else src.frame
    if not t:
        w.append("No timestamps. Only frame association is available")
    return Trajectory(
        p,
        q,
        np.asarray(t, np.int64) if t else None,
        np.asarray(ids, np.int64),
        frame,
        src.world,
        src.clock,
        src.scale,
        meta,
        tuple(w),
    )


def _canonical(src, path):
    if (
        src.times
        or src.extrinsic
        or src.unit != "m"
        or src.direction != "world_from_body"
        or src.world_axes not in (None, "FLU")
        or src.body_axes not in (None, "FLU")
    ):
        raise ValueError("Canonical input already uses FLU world_from_body and canonical units")
    with path.open(encoding="utf-8-sig") as f:
        if src.format == "json":
            obj = json.load(f)
            head, rows = obj["header"], obj["poses"]
        else:
            line = f.readline()
            if not line.startswith("# "):
                raise ValueError("Expected canonical '# ' JSON metadata line")
            head = json.loads(line[2:])
            rd = csv.reader(f)
            if next(rd, None) != COLUMNS:
                raise ValueError(f"Expected columns {COLUMNS}")
            rows = list(rd)
    if (
        not isinstance(head, dict)
        or head.get("convention") != CONVENTION
        or head.get("columns") != COLUMNS
    ):
        raise ValueError("Unknown canonical convention or column order")
    if (
        not isinstance(rows, list)
        or not rows
        or any(not isinstance(row, list) or len(row) != len(COLUMNS) for row in rows)
    ):
        raise ValueError("Missing or malformed canonical pose rows")
    for key in ("frame", "world", "clock", "scale"):
        if head.get(key) is not None and getattr(src, key) and getattr(src, key) != head.get(key):
            raise ValueError(f"Canonical {key} conflicts with supplied configuration")
    labels = Source(
        path=src.path,
        format=src.format,
        **{k: getattr(src, k) or head[k] for k in ("frame", "world", "clock", "scale")},
    )
    times = [r[1] for r in rows]
    stamps = (
        None if all(x == "" for x in times) else np.asarray([ns(x, 1) for x in times], np.int64)
    )
    q, w = normalize(np.asarray([r[5:9] for r in rows], float), src.renormalize)
    states = tuple(r[9] for r in rows)
    if not all(isinstance(x, str) for x in states):
        raise ValueError("Tracking states must be strings")
    cov = (
        None
        if all(r[10] == "" for r in rows)
        else np.asarray([json.loads(r[10]) for r in rows], float)
    )
    meta = {
        "source": src.model_dump(mode="json"),
        "sha256": checksum(path),
        "original": head["metadata"],
    }
    return Trajectory(
        np.asarray([r[2:5] for r in rows], float),
        q,
        stamps,
        np.asarray([int(str(r[0])) for r in rows], np.int64),
        labels.frame,
        labels.world,
        labels.clock,
        labels.scale,
        meta,
        tuple(head["warnings"] + w),
        states if any(states) else None,
        cov,
    )


def load_trajectory(path, format=None, *, base=".", **kwargs):
    source = path if isinstance(path, Source) else Source(path=str(path), format=format, **kwargs)
    file = Path(base) / source.path
    try:
        trajectory = (
            _canonical(source, file)
            if source.format in ("csv", "json")
            else _external(source, file, Path(base))
        )
        validate_trajectory(trajectory)
        for key in ("sha256", "times_sha256"):
            expected = getattr(source, key)
            if expected and expected != trajectory.metadata.get(key):
                raise ValueError(f"{key} mismatch. Input differs from the pinned benchmark")
        return trajectory
    except (KeyError, TypeError, ValueError, OverflowError, DecimalException, csv.Error) as exc:
        raise ValueError(f"{source.path}: {exc}") from exc


def convert_trajectory(trajectory, path):
    validate_trajectory(trajectory)
    if trajectory.metadata.get("axes_unresolved"):
        raise ValueError("Declare world_axes and body_axes before canonical conversion")
    path = Path(path)
    if path.suffix not in (".csv", ".json"):
        raise ValueError("Choose a .csv or .json destination")
    head = dict(
        convention=CONVENTION,
        columns=COLUMNS,
        metadata=trajectory.metadata,
        warnings=trajectory.warnings,
        **{k: getattr(trajectory, k) for k in ("frame", "world", "clock", "scale")},
    )

    def rows():
        for i, index in enumerate(trajectory.frame_indices):
            yield [
                int(index),
                "" if trajectory.timestamps_ns is None else int(trajectory.timestamps_ns[i]),
                *trajectory.positions[i].tolist(),
                *trajectory.orientations[i].tolist(),
                trajectory.states[i] if trajectory.states else "",
                ""
                if trajectory.covariance is None
                else json.dumps(trajectory.covariance[i].tolist()),
            ]

    with path.open("x", encoding="utf8", newline="") as f:
        if path.suffix == ".json":
            json.dump(dict(header=head, poses=list(rows())), f, allow_nan=False)
        else:
            f.write("# " + json.dumps(head, allow_nan=False) + "\n")
            writer = csv.writer(f)
            writer.writerow(COLUMNS)
            writer.writerows(rows())
    return path
