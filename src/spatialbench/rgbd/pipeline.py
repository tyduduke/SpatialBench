"""Dataset-major, sequential runs. Only aggregate summaries are published."""

import csv
import json
import os
import shutil
import sys
from datetime import datetime
from decimal import DecimalException
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from ..experiments import _common, _prepare, _scores, environment
from ..io import checksum, load_trajectory, ns
from ..model import Name, Policy, Schema
from .data import Sequence, inside, prepare, read_yaml
from .monitor import monitor
from .summary import save_summary


class Algorithm(Schema):
    name: str = Field(pattern="^[A-Za-z0-9][a-zA-Z0-9_-]*$")
    driver: Name
    config: Name
    enabled: bool = True


class Benchmark(Schema):
    project: Name = ".."
    pool: Name = "data/datasets"
    output: Name = "results"
    seed: int = Field(default=42, ge=0, lt=2**31)
    repetitions: PositiveInt = 1
    timeout_s: PositiveFloat = 600
    continue_on_error: bool = True
    algorithms: list[Algorithm] = Field(min_length=1)
    evaluation: Policy = Policy()

    @model_validator(mode="after")
    def validate_pipeline(self):
        if len({a.name for a in self.algorithms}) != len(self.algorithms):
            raise ValueError("Duplicate algorithm names")
        if self.evaluation.association not in (
            "nearest",
            "exact",
            "interpolate",
        ) or self.evaluation.alignment not in ("origin", "se3"):
            raise ValueError(
                "Metric RGB-D runs require timestamp matching and origin or se3 alignment"
            )
        if self.evaluation.interval == "frames" and self.evaluation.association == "interpolate":
            raise ValueError("Frame delta incompatible with interpolation")
        return self


def trajectory(file, world_axes):
    return load_trajectory(
        file,
        "tum",
        frame="camera",
        world_axes=world_axes,
        body_axes="RDF",
        clock="dataset",
        scale="metric",
        renormalize=True,
    )


def track_counts(stamps, valid):
    ok = np.isin(stamps, valid)
    gaps = np.flatnonzero(~ok & np.r_[True, ok[:-1]])
    ends = np.flatnonzero(ok & np.r_[False, ~ok[:-1]])
    delays = (stamps[ends] - stamps[gaps[: len(ends)]]) / 1e9
    return dict(
        tracked=int(ok.sum()),
        tracking_pct=100 * float(ok.mean()),
        losses=len(gaps),
        recovered=len(ends),
        recovery_s=float(delays.mean()) if len(delays) else None,
    )


def brief(score):
    m = score["metrics"]

    def rmse(key, unit):
        return m.get(key, {}).get(unit, {}).get("rmse")

    return dict(
        ate_m=rmse("ate", "translation_m"),
        ate_deg=rmse("ate", "rotation_deg"),
        rpe_m=rmse("rpe", "translation_m"),
        rpe_deg=rmse("rpe", "rotation_deg"),
        pairs=m.get("rpe", {}).get("translation_m", {}).get("count"),
        drift_pct=(score["drift"] or {}).get("translation_pct", {}).get("median"),
    )


def evaluate_output(folder, row, ref, stamps, policy):
    path = folder / "trajectory.tum"
    if path.is_file() and path.stat().st_size == 0:
        row.update(track_counts(stamps, np.array([], np.int64)))
        raise ValueError("No valid poses. Inspect tracking.csv")
    e = trajectory(path, "RDF")
    if not np.isin(e.timestamps_ns, stamps).all():
        raise ValueError("Driver returned timestamps outside the input schedule")
    row.update(track_counts(stamps, e.timestamps_ns))
    m = _prepare(e, ref, policy)
    if len(m.p) < len(e):
        row["unscored"] = len(e) - len(m.p)
    score = _scores(m, policy)
    row.update(
        brief(score),
        matched=len(m.p),
        trajectory_sha256=checksum(path),
        warnings=score["warnings"] + list(e.warnings),
        alignment_fit=score["alignment"],
    )
    if (folder / "online.tum").is_file():
        before = _prepare(trajectory(folder / "online.tum", "RDF"), ref, policy)
        row["online"] = brief(_scores(before, policy))
    if (folder / "tracking.csv").is_file():
        with (folder / "tracking.csv").open() as f:
            track = list(csv.DictReader(f))
        if [ns(x["time"]) for x in track] != stamps.tolist() or [
            ns(x["time"]) for x in track if x["state"] == "ok"
        ] != e.timestamps_ns.tolist():
            raise ValueError("Tracking log disagrees with poses or frame schedule")
        ms = np.array([float(x["ms"]) for x in track])
        if not np.isfinite(ms).all() or (ms < 0).any():
            raise ValueError("Invalid frame timings")
        row.update(mean_ms=float(ms.mean()), p95_ms=float(np.percentile(ms, 95)))
    row["status"] = "SUCCESS" if len(e) == len(stamps) else "PARTIAL"
    return m


def launch(base, job, view, folder, timeout, seed, row):
    folder.mkdir(parents=True)
    script = (base / job.driver).resolve(strict=True)
    args_file = (base / job.config).resolve(strict=True)
    shutil.copyfile(args_file, folder / "algorithm_config.yaml")
    row.update(driver_sha256=checksum(script), config_sha256=checksum(args_file), seed=seed)
    cmd = [
        "bash",
        str(script),
        "--dataset",
        str(view),
        "--config",
        str(args_file),
        "--output",
        str(folder),
        "--seed",
        str(seed),
    ]
    env = dict(os.environ, SPATIALBENCH_PYTHON=sys.executable)
    runtime = monitor(cmd, folder, env, timeout)
    (folder / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf8")
    row.update(runtime)
    if runtime["timeout"]:
        row.update(status="TIMEOUT", error=f"Exceeded {timeout:g}s")
    elif runtime["returncode"]:
        row.update(
            status="FAILED",
            error=f"Exit {runtime['returncode']}. Check {row['artifacts']}/stderr.log",
        )
    else:
        row["status"] = "INVALID_OUTPUT"


def dataset(root, limit, view, meta):
    cfg = Sequence.model_validate(read_yaml(root / "dataset.yaml"))
    if cfg.format != "tum_rgbd" or cfg.body_axes != "RDF":
        raise NotImplementedError("Requires registered TUM RGB-D and RDF camera axes")
    meta["profile"] = cfg.model_dump(mode="json")
    meta.update(prepare(root, cfg, view, limit))
    with (view / "frames.csv").open() as f:
        stamps = np.asarray([ns(x["time"]) for x in csv.DictReader(f)], np.int64)
    gt = trajectory(inside(root, cfg.ground_truth), cfg.world_axes)
    meta["gt_sha256"] = gt.metadata["sha256"]
    meta["gt_renormalized"] = int(
        (
            np.abs(
                np.linalg.norm(np.loadtxt(inside(root, cfg.ground_truth), ndmin=2)[:, 4:8], axis=1)
                - 1
            )
            > 1e-6
        ).sum()
    )
    return gt, stamps


def shared(results, policy):
    if len(results) < 2:
        return
    try:
        keys, scores = _common([m for _, m in results], policy)
        for (row, _), score in zip(results, scores, strict=True):
            row["common_count"] = len(keys)
            row.update({"common_" + k: v for k, v in brief(score).items()})
    except ValueError as exc:
        for row, _ in results:
            row["warnings"].append(f"Common coverage unavailable: {exc}")


def run_benchmark(
    config="configs/benchmark.yaml",
    *,
    dataset_name=None,
    algorithm=None,
    limit=0,
    demo=False,
    output=None,
):
    config = Path(config).resolve()
    cfg = Benchmark.model_validate(read_yaml(config))
    base = (config.parent / cfg.project).resolve()
    jobs = [a for a in cfg.algorithms if a.enabled and (not algorithm or a.name == algorithm)]
    if not jobs or limit < 0:
        raise ValueError("Check --algorithm or --limit")
    pool = base / cfg.pool
    if demo:
        if dataset_name:
            raise ValueError("Choose either --demo or --dataset")
        pool = base / "data" / "demo"
        if not (pool / "synthetic_loop/dataset.yaml").exists():
            from .demo import generate

            pool.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=pool) as t:
                generated = Path(t) / "synthetic_loop"
                generate(generated)
                generated.rename(pool / "synthetic_loop")
    roots = sorted(
        p.parent
        for p in pool.glob("*/dataset.yaml")
        if not dataset_name or p.parent.name == dataset_name
    )
    if not roots:
        raise ValueError(
            f"No datasets in {pool}. Run bash scripts/download_sample.sh or use --demo"
        )
    dest = Path(output).absolute() if output else base / cfg.output / "latest"
    if dest.is_symlink():
        raise ValueError(f"Use a real results folder, not a symlink: {dest}")
    if dest.exists():
        if output or not (dest / ".spatialbench-run").exists():
            raise ValueError(f"Use a new output folder: {dest}")
        dest.rename(dest.with_name("previous-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")))
    dest.mkdir(parents=True)
    (dest / ".spatialbench-run").touch()
    rows = []
    info = environment()
    info["cpu_logical"] = os.cpu_count()
    info["cpu_model"] = (
        next(
            (
                s.split(":", 1)[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            "unknown",
        )
        if Path("/proc/cpuinfo").is_file()
        else "unknown"
    )
    info["packages"].update({k: version(k) for k in ("opencv-python-headless", "psutil")})
    data = dict(
        environment=info,
        config=cfg.model_dump(mode="json"),
        datasets={},
        rows=rows,
        selection=dict(demo=demo, limit=limit, dataset=dataset_name, algorithm=algorithm),
    )
    errors = (
        ValueError,
        OSError,
        KeyError,
        IndexError,
        TypeError,
        OverflowError,
        DecimalException,
        yaml.YAMLError,
    )
    for root in roots:
        meta = {}
        data["datasets"][root.name] = meta
        with TemporaryDirectory(prefix="sb-") as tmp:
            view = Path(tmp) / "input"
            try:
                gt, stamps = dataset(root, limit, view, meta)
            except (*errors, NotImplementedError) as exc:
                for repeat, job in (
                    (i, job) for i in range(1, cfg.repetitions + 1) for job in jobs
                ):
                    rows.append(
                        dict(
                            dataset=root.name,
                            algorithm=job.name,
                            repeat=repeat,
                            status="INCOMPATIBLE"
                            if isinstance(exc, NotImplementedError)
                            else "INVALID_DATASET",
                            error=str(exc),
                        )
                    )
                if not cfg.continue_on_error:
                    break
                continue
            for repeat in range(1, cfg.repetitions + 1):
                valid = []
                for job in jobs:
                    sub = Path("artifacts") / root.name / job.name / f"trial-{repeat:02}"
                    row = dict(
                        dataset=root.name,
                        algorithm=job.name,
                        repeat=repeat,
                        frames=len(stamps),
                        artifacts=str(sub),
                        status="FAILED",
                    )
                    rows.append(row)
                    print(
                        f"[{root.name}] {job.name} #{repeat} / {len(stamps)} frames",
                        file=sys.stderr,
                        flush=True,
                    )
                    folder = dest / sub
                    try:
                        launch(base, job, view, folder, cfg.timeout_s, cfg.seed, row)
                        if row["status"] == "INVALID_OUTPUT":
                            m = evaluate_output(folder, row, gt, stamps, cfg.evaluation)
                            row.update(
                                fps=len(stamps) / row["seconds"],
                                rtf=meta["duration_s"] / row["seconds"],
                            )
                            valid.append((row, m))
                    except errors as exc:
                        row["error"] = str(exc)
                    if folder.is_dir():
                        state = {
                            k: row[k]
                            for k in ("algorithm", "dataset", "repeat", "status", "error")
                            if k in row
                        }
                        (folder / "status.json").write_text(
                            json.dumps(state, indent=2), encoding="utf8"
                        )
                    if not cfg.continue_on_error and row["status"] not in ("SUCCESS", "PARTIAL"):
                        save_summary(dest, data)
                        return dest, data
                shared(valid, cfg.evaluation)
    save_summary(dest, data)
    return dest, data
