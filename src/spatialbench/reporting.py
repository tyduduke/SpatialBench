"""Offline artifacts. Plotting imports are deferred until actually requested."""

import base64
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from jinja2 import Environment, PackageLoader, StrictUndefined


def dump(path, data):
    path.write_text(
        json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def _table(path, columns):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


def _stats(results):
    fields = [
        "run",
        "support",
        "metric",
        "component",
        "count",
        "rmse",
        "mean",
        "median",
        "std",
        "min",
        "max",
        "p90",
        "p95",
        "p99",
    ]
    data = {k: [] for k in fields}
    runs = results.get("runs", {"run": results})
    for label, group in (
        ("individual", runs),
        ("common", (results.get("common") or {}).get("runs", {})),
    ):
        for name, r in group.items():
            for metric, parts in r["metrics"].items():
                for unit, stats in parts.items():
                    row = dict(run=name, support=label, metric=metric, component=unit, **stats)
                    for col in data:
                        data[col].append(row.get(col))
    return data


def export_results(directory, path):
    result = json.loads((Path(directory) / "result.json").read_text(encoding="utf8"))
    file = Path(path)
    if file.exists():
        raise ValueError(f"Output exists: {file}")
    if file.suffix == ".json":
        dump(file, result)
    elif file.suffix == ".csv":
        _table(file, _stats(result))
    else:
        raise ValueError("Export file must end in .csv or .json")
    return file


def _plots(run, folder, index):
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    folder.mkdir(exist_ok=True)
    images = []
    ink, teal, rust = "#18354b", "#007c78", "#ba4926"

    def new(w, h):
        fig = Figure(figsize=(w, h), layout="constrained")
        FigureCanvasAgg(fig)
        return fig

    def finish(fig, caption):
        path = folder / f"run-{index:02}-{len(images):02}.png"
        fig.savefig(path, dpi=125)
        images.append((caption, base64.b64encode(path.read_bytes()).decode()))
        fig.clear()

    def style(ax, title, xlabel, ylabel):
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=12)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(True, alpha=0.23)
        ax.tick_params(labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    assoc = run["association"]
    x = np.asarray(assoc["axis"])
    label = "Elapsed time (s)" if run["axis_unit"] == "s" else "Reference frame offset"
    fig = new(11, 4.3)
    xy = fig.add_subplot(121)
    xyz = fig.add_subplot(122, projection="3d")
    paths = []
    for key, name, color, ls in (
        ("reference_positions_m", "Reference", ink, "-"),
        ("positions_m", "Estimate", rust, "--"),
    ):
        p = np.array(run[key])
        paths.append(p)
        cuts = np.flatnonzero(np.diff(assoc["segment"])) + 1
        for n, section in enumerate(np.split(p, cuts)):
            options = dict(
                color=color,
                ls=ls,
                label=None if n else name,
                lw=1.6,
                marker="." if len(section) < 3 else None,
            )
            xy.plot(*section[:, :2].T, **options)
            xyz.plot(*section.T, **options)
    style(xy, "Matched path", "X (m)", "Y (m)")
    xy.set_aspect("equal", adjustable="datalim")
    xy.legend(frameon=False, fontsize=8)
    xyz.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    xyz.tick_params(labelsize=7)
    extent = np.ptp(np.vstack(paths), axis=0)
    xyz.set_box_aspect(np.maximum(extent, max(extent.max(), 1e-6) * 0.12))
    finish(fig, "Matched trajectories in plan and 3D")

    def shade(ax):
        for gap in run["gaps"]:
            ax.axvspan(gap["start"], gap["end"], color=rust, alpha=0.14)
        for event in run.get("run", {}).get("events", []):
            if isinstance(event.get("axis"), (float, int)):
                ax.axvline(event["axis"], color=ink, ls=":", lw=1)
                if event.get("recovered") is not None:
                    ax.axvline(event["recovered"], color=teal, ls=":", lw=1)

    for name, values in run["samples"].items():
        if not values["start"]:
            continue
        fig = new(11, 5.2)
        axs = fig.subplots(2, 2, width_ratios=[2.3, 1])
        for row, (key, unit, color) in enumerate(
            [("translation_m", "m", teal), ("rotation_deg", "deg", rust)]
        ):
            ax, hist = axs[row]
            sample = np.asarray(values[key])
            ax.scatter(x[values["end"]], sample, s=7, color=color, linewidths=0)
            shade(ax)
            style(ax, f"{name.upper()} · {key.split('_')[0]}", label, unit)
            hist.hist(sample, bins=min(32, max(5, int(len(sample) ** 0.5))), color=color)
            style(hist, "Distribution", unit, "Samples")
        finish(fig, f"{name.upper()} samples and distributions")
    if "residual_ns" in assoc:
        fig = new(11, 2.2)
        ax = fig.subplots()
        ax.scatter(x, np.array(assoc["residual_ns"]) / 1e6, s=6, color=ink)
        shade(ax)
        style(ax, "Timestamp residual", label, "ms")
        finish(fig, "Corrected estimate minus matched reference time")
    return images


def generate_report(directory):
    folder = Path(directory)
    data = json.loads((folder / "result.json").read_text(encoding="utf8"))
    env = Environment(
        loader=PackageLoader("spatialbench", "."), autoescape=True, undefined=StrictUndefined
    )
    runs = data.get("runs", {"run": data})
    plots = {key: _plots(run, folder / "plots", i) for i, (key, run) in enumerate(runs.items(), 1)}
    html = env.get_template("report.html").render(data=data, runs=runs, plots=plots)
    path = folder / "report.html"
    path.write_text(html, encoding="utf8")
    return path


def _write(result, folder):
    folder.mkdir(exist_ok=True)
    dump(folder / "result.json", result)
    _table(folder / "metrics.csv", _stats(result))
    cfg = result.get("config") or {
        k: result[k]
        for k in ("evaluation", "estimate", "reference", "run", "dataset")
        if k in result
    }
    (folder / "config.resolved.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf8"
    )
    dump(folder / "warnings.json", result["warnings"])
    if result["kind"] == "comparison":
        (folder / "replay.yaml").write_text(
            yaml.safe_dump(result["replay"], sort_keys=False), encoding="utf8"
        )
        for key, run in result["runs"].items():
            _write(run, folder / "runs" / key)
    else:
        for key in ("alignment", "provenance", "excluded"):
            dump(folder / f"{key}.json", result[key])
        _table(folder / "association.csv", result["association"])
        for key, series in result["samples"].items():
            _table(folder / f"{key}.csv", series)


def save_results(result, output):
    out = Path(output)
    if out.exists():
        raise ValueError(f"Output exists. Choose a new results directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "output"
        root.mkdir()
        if result["kind"] == "comparison":
            (root / "runs").mkdir()
        _write(result, root)
        generate_report(root)
        root.rename(out)
    return out
