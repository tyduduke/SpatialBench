"""Reproduce a single evaluation in memory using the public API."""

from pathlib import Path

import spatialbench as sb

base = Path(__file__).parent
shared = dict(
    format="tum",
    world_axes="FLU",
    body_axes="FLU",
    frame="body",
    scale="metric",
    clock="simulation",
)
estimate = sb.load_trajectory(base / "continuous.tum", **shared)
truth = sb.load_trajectory(base / "reference.tum", **shared)
result = sb.evaluate(estimate, truth, sb.Policy(association="exact"))
print(result["metrics"]["ate"]["translation_m"])
