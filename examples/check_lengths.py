"""Independent check on persisted TUM rows. Exclude every missing 10 Hz interval."""

import math
from decimal import Decimal
from pathlib import Path

import yaml


def check(folder):
    folder = Path(folder)
    cfg = yaml.safe_load((folder / "benchmark.yaml").read_text(encoding="utf8"))
    ids = [r["id"] for r in cfg["runs"]]
    if ids != ["continuous", "partial", "oscillating"]:
        raise ValueError(f"Unexpected run order {ids}")
    for index, run in enumerate(cfg["runs"], 1):
        rows = []
        with (folder / run["estimate"]["path"]).open(encoding="utf8") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                fields = line.split()
                if len(fields) != 8:
                    raise ValueError(f"Invalid TUM row {line}")
                rows.append((Decimal(fields[0]), tuple(float(x) for x in fields[1:4])))
        total = 0.0
        gaps = 0
        for (ta, a), (tb, b) in zip(rows[:-1], rows[1:], strict=True):
            if tb <= ta:
                raise ValueError("Non-increasing time")
            if tb - ta != Decimal("0.1"):
                gaps += 1
                continue
            total += math.dist(a, b)
        if not math.isfinite(total) or total <= 100:
            raise ValueError(f"{run['id']} requires >100 m of continuous segments")
        print(f"Run {index:02d}  {run['id']:12}  {total:.3f} m  {len(rows)} poses  {gaps} gaps")


if __name__ == "__main__":
    check(Path(__file__).parent)
