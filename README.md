<div align="center">

# SpatialBench

**Benchmark RGB-D odometry and SLAM from camera frames to a single comparison report.**

[![Version 2.0.0](https://img.shields.io/badge/SpatialBench-2.0.0-123148?style=flat-square)](pyproject.toml)
[![Python 3.12 or 3.13](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3275A8?style=flat-square)](pyproject.toml)
[![Ubuntu 24.04 and WSL 2](https://img.shields.io/badge/Ubuntu-24.04%20%7C%20WSL%202-00796B?style=flat-square)](#installation)
[![CPU only](https://img.shields.io/badge/Compute-CPU-526777?style=flat-square)](#quick-start)

[Quick start](#quick-start) &nbsp;·&nbsp; [TUM RGB-D](#tum-rgb-d-benchmark) &nbsp;·&nbsp; [Results](#reading-the-results) &nbsp;·&nbsp; [Tests](#tests) &nbsp;·&nbsp; [Engineering guide](docs/ENGINEERING.md)

</div>

## Overview

SpatialBench runs three estimators on the same synchronized color and depth images.
Each Bash driver estimates camera poses from the images and calibration alone.
SpatialBench then matches the estimates to ground truth, aligns the trajectories and
compares accuracy, tracking coverage and resource use in **one self-contained HTML report**.

| Estimator | How it estimates motion | Driver |
| :--- | :--- | :--- |
| **ORB-VO** | Matches binary features between frames and solves for pose using depth. | [orb_vo.sh](drivers/orb_vo.sh) |
| **KLT-VO** | Tracks corners with optical flow and checks each track in both directions. | [klt_vo.sh](drivers/klt_vo.sh) |
| **Keyframe SLAM** | Tracks sparse landmarks, detects loop closures and optimizes a pose graph. | [keyframe_slam.sh](drivers/keyframe_slam.sh) |

The two visual odometry (VO) baselines estimate motion frame by frame. The lightweight
SLAM baseline also builds a map and can revise earlier poses after a loop closure.

## Installation

Use Bash on Ubuntu 24.04 or Ubuntu under WSL 2. Start in the repository root, the
directory containing `pyproject.toml`. On WSL, keeping the checkout in the Linux
filesystem helps when reading many small images.

Install the system tools and [uv](https://docs.astral.sh/uv/), then create the project environment.

```bash
sudo apt update
sudo apt install -y ca-certificates curl unzip
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

bash scripts/setup.sh
source .venv/bin/activate
```

The setup script uses `uv sync --locked --python 3.12` to obtain Python 3.12 if needed
and install the dependencies in [uv.lock](uv.lock). The benchmarks run on CPU without
ROS or a display server. In a new terminal, return to the repository root and run
`source .venv/bin/activate`.

## Quick start

Run all three estimators on a locally rendered, 61-frame RGB-D loop. After installation,
this example works offline and keeps its images in `data/demo/`, separate from the dataset pool.

```bash
bash scripts/run_benchmark.sh --demo
```

Open **`results/latest/report.html`** in a browser. On WSL, open the containing folder with
`explorer.exe results/latest`. A completed demo has three rows, one for each estimator.

## TUM RGB-D benchmark

Download the Freiburg 1 Desk sequence and run the full benchmark.

```bash
bash scripts/download_sample.sh
bash scripts/run_benchmark.sh
```

The [download script](scripts/download_sample.sh) fetches about 344 MB, verifies the
SHA-256 checksum and extracts the sequence to `data/datasets/freiburg1_desk/`.
Allow at least 3 GB of free space. The [camera profile](configs/freiburg1_desk.yaml)
includes intrinsics, distortion coefficients and depth scale. The script reuses the
cached archive. If verification fails, move the affected archive out of `data/cache/`
before downloading it again.

By default, SpatialBench visits every sequence with a `dataset.yaml` in
`data/datasets/` in directory-name order. It runs each enabled driver in sequence
using [configs/benchmark.yaml](configs/benchmark.yaml).

<details>
<summary><strong>Filter a run or choose a separate output directory</strong></summary>

```bash
# Run the full pool with an explicit configuration.
spatialbench run --config configs/benchmark.yaml

# Process only the first 120 synchronized pairs with KLT-VO.
spatialbench run --dataset freiburg1_desk --algorithm klt_vo --limit 120

# Save a full run in a new directory.
spatialbench run --output results/experiment01
```

A custom output directory must be new. The default workflow moves the previous
`results/latest/` to a timestamped `results/previous-*` directory.

</details>

## Reading the results

Start with **tracking coverage**. An estimator that misses difficult frames can have
a low error on the remaining frames. Expand **Errors on shared samples** to compare
runs on the same reference timestamps and relative motion intervals.

| File under `results/latest/` | Contents |
| :--- | :--- |
| `report.html` | One summary for the batch, including failed runs and warnings. |
| `summary.csv` | One row per sequence, algorithm and trial for spreadsheet analysis. |
| `summary.json` | Metrics, settings, environment, input hashes and diagnostics. |
| `artifacts/` | Trajectories, per-frame tracking, parameters and logs. Keyframe SLAM also saves its online trajectory and sparse map. |

The default evaluation reports absolute trajectory error (ATE) after rigid SE(3)
alignment and relative pose error (RPE) over one second. Errors are root mean square
values in meters and degrees. See the [metric definitions](docs/ENGINEERING.md#metrics-and-coverage)
for matching tolerances and gap handling.

To rebuild the summary from saved results without running the estimators again, use
`spatialbench report results/latest`.

## Tests

```bash
# Run the offline suite.
python -m pytest -q

# After downloading Freiburg 1 Desk, run the full-sequence integration test.
SB_REAL=1 python -m pytest -q tests/test_real_tum.py
```

<details>
<summary><strong>Evaluate existing trajectories</strong></summary>

The Python API and the `evaluate` and `compare` commands also accept saved trajectories.
These commands retain their own result format. The three synthetic trajectories in
[examples/](examples/) each exceed 100 meters and exercise the evaluation engine
independently of the RGB-D drivers.

```bash
python examples/check_lengths.py
python examples/evaluate.py
spatialbench compare --suite examples/benchmark.yaml --output results/legacy
```

</details>

## Further reading

- [Engineering guide](docs/ENGINEERING.md) · Python API, calibration, algorithm details and reproducibility
- [Add a sequence](docs/ENGINEERING.md#adding-a-sequence) · Dataset layout and timestamp conventions
- [Driver interface](docs/ENGINEERING.md#driver-interface) · Standalone commands and output files
- [Dataset credits](docs/ENGINEERING.md#dataset-credits) · TUM RGB-D sources and citation
