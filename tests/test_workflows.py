"""End-to-end checks for the 120 second, three-run demo and the existing CLI."""

import json
from pathlib import Path

import pytest

import spatialbench as sb
from spatialbench.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples"
SUITE = EXAMPLE / "benchmark.yaml"


def test_compare_cli(tmp_path, capsys):
    out = tmp_path / "suite"
    assert main(["compare", "--suite", str(SUITE), "--output", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["common_count"] == 1141
    result = json.loads((out / "result.json").read_text())
    reference = {
        "continuous": (1201, 1191, 0.04095159578473842, 0.04755841994971928),
        "partial": (1141, 1121, 0.012742722818450913, 0.015217469836728748),
        "oscillating": (1201, 1191, 0.16537940257083766, 0.21288945814723587),
    }
    assert list(result["runs"]) == list(reference)
    assert result["runs"]["partial"]["coverage"]["gap_count"] == 1
    assert result["runs"]["partial"]["excluded"]["reference"] == list(range(450, 510))
    assert result["common"]["count"] == 1141
    assert list(result["common"]["runs"]) == list(reference)
    keys = result["common"]["keys"]
    for name, (poses, pairs, ate, rpe) in reference.items():
        r = result["runs"][name]
        assert r["coverage"]["matches"] == poses
        assert r["metrics"]["rpe"]["translation_m"]["count"] == pairs
        assert r["metrics"]["ate"]["translation_m"]["rmse"] == pytest.approx(ate, abs=1e-9)
        assert r["metrics"]["rpe"]["translation_m"]["rmse"] == pytest.approx(rpe, abs=1e-9)
        common = result["common"]["runs"][name]
        assert common["metrics"]["rpe"]["translation_m"]["count"] == 1121
        samples = common["samples"]["rpe"]
        for side in ("start", "end"):
            assert samples[side] == result["common"]["runs"]["continuous"]["samples"]["rpe"][side]
        assert all(
            keys[b] - keys[a] == 1_000_000_000
            for a, b in zip(samples["start"], samples["end"], strict=True)
        )
        assert (out / "runs" / name / "metrics.csv").exists()
    assert (out / "report.html").read_text(encoding="utf8").count("data:image/png;base64,") == 12
    assert len(list((out / "plots").glob("*.png"))) == 12
    assert sb.read_suite(out / "config.resolved.yaml") == sb.read_suite(SUITE)
    rerun = sb.compare_runs(out / "replay.yaml")
    assert rerun["common"] == result["common"]
    for name in reference:
        assert rerun["runs"][name]["metrics"] == result["runs"][name]["metrics"]
    assert main(["compare", "--suite", str(SUITE), "--output", str(out)]) == 2


def test_evaluate_cli(tmp_path):
    out = tmp_path / "case"
    argv = [
        "evaluate",
        "--estimate",
        str(EXAMPLE / "continuous.tum"),
        "--ground-truth",
        str(EXAMPLE / "reference.tum"),
        "--format",
        "tum",
        "--scale",
        "metric",
        "--world-axes",
        "FLU",
        "--body-axes",
        "FLU",
        "--frame",
        "body",
        "--clock",
        "simulation",
        "--output",
        str(out),
        "--metrics",
        "ate",
    ]
    assert main(argv) == 0
    for file in (
        "ate.csv",
        "result.json",
        "association.csv",
        "metrics.csv",
        "warnings.json",
        "alignment.json",
        "provenance.json",
        "report.html",
    ):
        assert (out / file).is_file()
    assert not (out / "rpe.csv").exists()
    assert main(["report", str(out)]) == 0
    for fmt in ("csv", "json"):
        path = tmp_path / ("copy." + fmt)
        args = ["export", str(out), "--format", fmt, "--output", str(path)]
        assert (
            main(args) == 0
            and path.read_bytes()
            == (out / ("metrics.csv" if fmt == "csv" else "result.json")).read_bytes()
        )
        assert main(args) == 2


def test_commands(tmp_path):
    for cmd in ("formats", "version"):
        assert main([cmd]) == 0
    for cmd in ("validate", "inspect"):
        assert main([cmd, str(EXAMPLE / "reference.tum"), "--format", "tum"]) == 0
    assert (
        main(
            [
                "convert",
                str(EXAMPLE / "reference.tum"),
                "--format",
                "tum",
                "--world-axes",
                "FLU",
                "--body-axes",
                "FLU",
                "--output",
                str(tmp_path / "ref.json"),
            ]
        )
        == 0
    )
    assert main(["inspect", "missing", "--format", "tum"]) == 2


def test_manifest_errors(tmp_path):
    path = tmp_path / "bad.yaml"
    for change in [
        ("schema_version: 1", "schema_version: 2"),
        ("name: Three", "name: a\nname: Three"),
        ("id: partial", "id: CONTINUOUS"),
        ("delta: 1", "delt: 1"),
    ]:
        original = SUITE.read_text(encoding="utf8")
        assert change[0] in original
        path.write_text(original.replace(*change), encoding="utf8")
        with pytest.raises(ValueError):
            sb.read_suite(path)
    with pytest.raises(ValueError, match="Run continuous"):
        suite = sb.read_suite(SUITE)
        run = suite.runs[0]
        sb.compare_runs(
            suite.model_copy(
                update={
                    "runs": [
                        run.model_copy(update={"estimate": sb.Source(path="missing", format="tum")})
                    ]
                }
            ),
            base=EXAMPLE,
        )


@pytest.mark.parametrize(
    "config",
    [
        {"interval": "frames", "delta": 0.5},
        {"fit_first": 3, "alignment": "origin"},
        {"association": "frame", "offset_ns": 1},
        {"metrics": []},
        {"metrics": ["ate", "ate"]},
        {"delta": -1},
    ],
)
def test_invalid_config(config):
    with pytest.raises(ValueError):
        sb.Policy(**config)


def test_expected_and_event_metrics():
    r = sb.compare_runs(SUITE)["runs"]["partial"]
    t = r["tracking"]
    assert t["continuity_pct"] == pytest.approx(100 * 1141 / 1201)
    assert t["missing_expected"] == 60
    assert t["recovery_duration"]["mean"] == 6
    assert t["recovery_samples"][0]["post_ate_m"] == r["samples"]["ate"]["translation_m"][450]
    assert t["reached_final_sample"] is True
