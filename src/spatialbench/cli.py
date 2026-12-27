"""Command line front end. All scoring happens in the Python API."""

import argparse
import json
import sys
from pathlib import Path

import yaml

from .experiments import compare_runs, environment, evaluate
from .io import FORMATS, convert_trajectory, load_trajectory
from .model import Policy
from .reporting import export_results, generate_report


def parser():
    p = argparse.ArgumentParser(prog="spatialbench", description="Offline trajectory evaluation")
    commands = p.add_subparsers(dest="cmd", required=True)
    run = commands.add_parser("run", help="Run RGB-D drivers and generate one summary")
    run.add_argument("--config", default="configs/benchmark.yaml")
    run.add_argument("--dataset", dest="dataset_name", help="Dataset directory name")
    run.add_argument("--algorithm", help="Configured algorithm name")
    run.add_argument(
        "--limit", type=int, default=0, help="First N synchronized frames (0 means all)"
    )
    run.add_argument("--demo", action="store_true", help="Use only the offline synthetic sequence")
    run.add_argument("--output", help="New results directory")
    commands.add_parser("formats", help="List input profiles")
    commands.add_parser("version", help="Show the environment")
    for cmd in ("inspect", "validate", "convert"):
        a = commands.add_parser(cmd, help=cmd.capitalize() + " a trajectory")
        a.add_argument("path")
        a.add_argument("--format", choices=FORMATS, required=True)
        a.add_argument("--times")
        a.add_argument("--world-axes")
        a.add_argument("--body-axes")
        a.add_argument("--frame")
        a.add_argument("--clock")
        a.add_argument("--world")
        a.add_argument("--scale", choices=["metric", "ambiguous"])
        a.add_argument("--renormalize", action="store_true")
        if cmd == "convert":
            a.add_argument("--output", required=True)
    a = commands.add_parser(
        "evaluate", help="Score two trajectories in matching coordinate conventions"
    )
    a.add_argument("--estimate", required=True)
    a.add_argument("--ground-truth", required=True)
    a.add_argument(
        "--format", choices=FORMATS, required=True, help="Estimate and default reference profile"
    )
    a.add_argument("--gt-format", choices=FORMATS)
    a.add_argument("--times")
    a.add_argument("--gt-times")
    a.add_argument("--world-axes", help="Shared source world axes, e.g. FLU")
    a.add_argument("--body-axes", help="Shared tracked axes, e.g. RDF")
    a.add_argument("--frame", help="Physical frame shared by both inputs")
    a.add_argument("--clock", help="Common time base")
    a.add_argument("--world", help="Shared world, required for unaligned evaluation")
    a.add_argument(
        "--scale", choices=["metric", "ambiguous"], help="Estimate scale. Reference is metric"
    )
    a.add_argument("--alignment", choices=["none", "origin", "se3", "sim3"], default="se3")
    a.add_argument("--fit-first", type=int)
    a.add_argument(
        "--association", choices=["exact", "nearest", "frame", "interpolate"], default="nearest"
    )
    a.add_argument("--tolerance-ns", type=int, default=20_000_000)
    a.add_argument("--offset-ns", type=int, default=0)
    a.add_argument("--max-gap-ns", type=int, default=500_000_000)
    a.add_argument("--max-frame-gap", type=int, default=1)
    a.add_argument("--interval", choices=["frames", "seconds", "meters"], default="seconds")
    a.add_argument("--delta", type=float, default=1.0)
    a.add_argument("--endpoint-tolerance", type=float, default=0.02)
    a.add_argument("--metrics", default="ate,rpe")
    a.add_argument("--output", required=True)
    a = commands.add_parser("compare", help="Evaluate a versioned YAML suite")
    a.add_argument("--suite", required=True)
    a.add_argument("--output", required=True)
    a = commands.add_parser("report", help="Rebuild HTML and PNG from result.json")
    a.add_argument("directory")
    a = commands.add_parser("export", help="Export scores or full results")
    a.add_argument("directory")
    a.add_argument("--format", choices=("json", "csv"), required=True)
    a.add_argument("--output", required=True)
    return p


def dispatch(a):
    if a.cmd == "formats":
        return FORMATS
    if a.cmd == "version":
        return environment()
    if a.cmd in ("inspect", "validate", "convert"):
        t = load_trajectory(
            a.path,
            a.format,
            times=a.times,
            world_axes=a.world_axes,
            body_axes=a.body_axes,
            frame=a.frame,
            world=a.world,
            scale=a.scale,
            clock=a.clock,
            renormalize=a.renormalize,
        )
        if a.cmd == "convert":
            return str(convert_trajectory(t, a.output))
        return dict(
            samples=len(t),
            timestamps=t.timestamps_ns is not None,
            frame=t.frame,
            world=t.world,
            clock=t.clock,
            scale=t.scale,
            warnings=t.warnings,
            sha256=t.metadata["sha256"],
            scope="structural validation",
            bounds=[t.positions.min(0).tolist(), t.positions.max(0).tolist()],
        )
    if a.cmd == "report":
        summary = Path(a.directory) / "summary.json"
        if summary.is_file():
            from .rgbd.summary import save_summary

            save_summary(summary.parent, json.loads(summary.read_text(encoding="utf8")))
            return str(summary.parent / "report.html")
        return str(generate_report(a.directory))
    if a.cmd == "export":
        if Path(a.output).suffix != "." + a.format:
            raise ValueError("Export extension must match --format")
        return str(export_results(a.directory, a.output))
    if a.cmd == "compare":
        result = compare_runs(a.suite, output=a.output)
        return dict(
            output=a.output,
            runs=list(result["runs"]),
            common_count=(result["common"] or {}).get("count"),
            warnings=result["warnings"],
        )
    common = dict(
        frame=a.frame, world=a.world, clock=a.clock, world_axes=a.world_axes, body_axes=a.body_axes
    )
    est = load_trajectory(a.estimate, a.format, times=a.times, scale=a.scale, **common)
    gt = load_trajectory(
        a.ground_truth, a.gt_format or a.format, times=a.gt_times, scale="metric", **common
    )
    values = {k: getattr(a, k) for k in Policy.model_fields}
    values["metrics"] = a.metrics.split(",")
    r = evaluate(est, gt, Policy(**values), output=a.output)
    return dict(
        output=a.output, metrics=r["metrics"], coverage=r["coverage"], warnings=r["warnings"]
    )


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.cmd == "run":
            from .rgbd.pipeline import run_benchmark

            params = vars(args).copy()
            params.pop("cmd")
            dest, data = run_benchmark(**params)
            failures = [r for r in data["rows"] if r["status"] not in ("SUCCESS", "PARTIAL")]
            print(
                json.dumps(
                    {
                        "report": str(dest / "report.html"),
                        "jobs": len(data["rows"]),
                        "failed": len(failures),
                    },
                    indent=2,
                )
            )
            return 1 if failures else 0
        print(json.dumps(dispatch(args), indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, OverflowError, yaml.YAMLError) as e:
        print(f"spatialbench: {e}", file=sys.stderr)
        return 2
