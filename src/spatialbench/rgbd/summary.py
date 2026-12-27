"""Publish exactly one self-contained aggregate HTML page and its CSV/JSON data."""

import csv
import json

from jinja2 import Environment, PackageLoader, StrictUndefined


def save_summary(folder, data):
    rows = data["rows"]
    (folder / "summary.json").write_text(
        json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2), encoding="utf8"
    )
    columns = "dataset algorithm repeat status frames tracked tracking_pct losses recovered recovery_s matched ate_m ate_deg rpe_m rpe_deg pairs drift_pct common_count common_ate_m common_rpe_m common_rpe_deg common_pairs seconds fps rtf mean_ms p95_ms cpu_pct peak_mib error".split()
    with (folder / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    env = Environment(
        loader=PackageLoader("spatialbench", "."), undefined=StrictUndefined, autoescape=True
    )
    html = env.get_template("summary.html").render(
        data=data,
        rows=rows,
        success=sum(r["status"] == "SUCCESS" for r in rows),
        partial=sum(r["status"] == "PARTIAL" for r in rows),
    )
    (folder / "report.html").write_text(html, encoding="utf8")
