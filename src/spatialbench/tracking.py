"""Additional metrics with explicit denominators and event annotations."""

import numpy as np

from .metrics import statistics


def drift(m, i, j, trans, rot):
    traveled = m.distance[j] - m.distance[i]
    ok = traveled > 1e-9
    return dict(
        denominator="reference arc length per RPE pair (m)",
        stationary_excluded=int((~ok).sum()),
        translation_pct=statistics(100 * trans[ok] / traveled[ok]),
        rotation_deg_per_m=statistics(rot[ok] / traveled[ok]),
    )


def tracking_summary(result, scheduled, events):
    summary = {}
    rows = result["association"]
    if scheduled:
        if result["evaluation"]["association"] == "interpolate":
            raise ValueError("An expected reference schedule needs one-to-one association")
        count = result["coverage"]["reference_total"]
        last = rows["reference_left"][-1]
        summary.update(
            expected_samples=count,
            missing_expected=count - result["coverage"]["matches"],
            continuity_pct=result["coverage"]["reference_pct"],
            reached_final_sample=last == count - 1,
            last_sample_progress_pct=100 * (last + 1) / count,
        )
    losses = [event for event in events if event.kind == "loss"]
    if losses:
        times = rows["axis"]
        recovery = []
        for event in losses:
            if event.recovered is None:
                continue
            i = int(np.searchsorted(times, event.recovered))
            row = dict(duration=event.recovered - event.axis, recovered=event.recovered)
            if i < len(times) and "ate" in result["samples"]:
                row.update(
                    first_match=times[i], post_ate_m=result["samples"]["ate"]["translation_m"][i]
                )
            recovery.append(row)
        summary.update(
            annotated_losses=len(losses),
            recovery_success_pct=100 * len(recovery) / len(losses),
            recovery_unit=result["axis_unit"],
            recovery_samples=recovery,
            recovery_duration=statistics([r["duration"] for r in recovery]),
        )
    return summary
