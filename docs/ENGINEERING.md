# SpatialBench engineering guide

[README](../README.md) · [Sequences](#adding-a-sequence) · [Drivers](#driver-interface) · [Estimators](#estimators) · [Metrics](#metrics-and-coverage) · [Runtime](#runtime-and-reproducibility)

## Running a batch

[configs/benchmark.yaml](../configs/benchmark.yaml) defines the dataset pool, enabled
drivers, parameter files, repetition count, random seed, timeout and evaluation policy.
SpatialBench resolves `project` relative to the configuration file's parent directory.
Other configured project paths are relative to that resolved project root. An explicit
`--output` path is relative to the current working directory.

Run the Python API from the repository root with the project environment active.

```python
from spatialbench.rgbd.pipeline import run_benchmark

folder, summary = run_benchmark("configs/benchmark.yaml", demo=True)
print(folder / "report.html")
for row in summary["rows"]:
    print(row["algorithm"], row["status"], row.get("ate_m"))
```

The scheduler visits sequences in directory-name order. For each repetition it runs
the enabled drivers sequentially in configuration order and then compares their shared
coverage. The terminal shows progress. Each trial writes raw outputs under
`artifacts/<dataset>/<algorithm>/trial-01/` with the trial number incremented for repeats.
The entire batch produces one HTML summary and corresponding CSV and JSON files.

| Exit code | Meaning |
| :---: | :--- |
| `0` | All runs finished with `SUCCESS` or `PARTIAL` status. |
| `1` | At least one job failed, timed out, produced invalid output or encountered an invalid or incompatible dataset. |
| `2` | The command could not start or its arguments were invalid. |

With the default `continue_on_error: true`, a failed job remains in the summary and
the scheduler moves on. Inspect the trial's `status.json` and `stderr.log` when available.

### Implementation

| Module | Responsibility |
| :--- | :--- |
| [data.py](../src/spatialbench/rgbd/data.py) | Validate calibration, pair frames and prepare driver inputs. |
| [vision.py](../src/spatialbench/rgbd/vision.py) | Project depth, solve camera poses and run both odometry methods. |
| [graph.py](../src/spatialbench/rgbd/graph.py) | Maintain keyframes, verify loop candidates and optimize the pose graph. |
| [driver.py](../src/spatialbench/rgbd/driver.py) | Run the selected estimator and write poses and frame timings. |
| [monitor.py](../src/spatialbench/rgbd/monitor.py) | Sample the driver process tree and enforce the timeout. |
| [pipeline.py](../src/spatialbench/rgbd/pipeline.py) | Schedule runs and pass trajectories to the evaluation engine. |
| [summary.py](../src/spatialbench/rgbd/summary.py) | Write CSV and JSON and render the HTML summary with Jinja2. |

[pyproject.toml](../pyproject.toml) declares dependencies and [uv.lock](../uv.lock)
pins the environment. NumPy and SciPy handle geometry and sparse optimization.
Headless OpenCV provides features, optical flow and pose estimation. PyYAML parses
configuration files and Pydantic validates them. The monitor uses psutil. Matplotlib
supports the separate trajectory evaluation commands. Keep the source checkout for
the drivers, configurations, examples and tests.

## Adding a sequence

Create one directory per sequence under `data/datasets/`. The scheduler discovers
directories containing `dataset.yaml`. Pass the directory name to `--dataset` to select
one. Use [the Freiburg 1 Desk profile](../configs/freiburg1_desk.yaml) as a template
and provide calibration and coordinate conventions for the actual sensor.

| File | Required contents |
| :--- | :--- |
| `dataset.yaml` | Sequence identity, source, calibration, file paths, axes and pairing tolerance. |
| `rgb.txt` | One decimal timestamp in seconds and a relative path to a color PNG per line. |
| `depth.txt` | One decimal timestamp in seconds and a relative path to a registered depth PNG per line. |
| `groundtruth.txt` | TUM poses in the order `timestamp x y z qx qy qz qw`. |

Use strictly increasing timestamps. SpatialBench stores time as integer nanoseconds.
Each depth image must be a single-channel unsigned 16-bit PNG registered to the color
image. Zero marks missing depth.

### Camera model

The sample profile uses the following Freiburg 1 calibration.

| Parameter | Value |
| :--- | :--- |
| Image dimensions | 640 × 480 pixels |
| Focal lengths `fx, fy` | 517.3, 516.5 pixels |
| Principal point `cx, cy` | 318.6, 255.3 pixels |
| Distortion `k1, k2, p1, p2, k3` | 0.2624, -0.9531, -0.0054, 0.0026, 1.1633 |
| Depth scale | 5,000 raw units per meter |

The estimator reads depth at the feature pixel, divides by the depth scale and
back-projects along a calibrated ray. The pose solver uses the same distortion model.
The pipeline applies no additional depth correction.

Poses use the `world_from_camera` transform. Camera axes point right, down and forward
(RDF). The sample profile declares forward, left and up (FLU) as the reference world
basis. Each estimate uses the initial camera frame as its world frame. The evaluator
converts both trajectories to a common basis before fitting SE(3). A fixed global
rotation of the world basis leaves the aligned errors unchanged.

### Synchronization and reference data

Each RGB frame proposes its nearest depth frame within 20 ms by default. When several
RGB frames select the same depth frame, the smallest absolute time difference wins.
Ties favor the earlier RGB frame. The pipeline skips unmatched frames without filling
gaps. It separately matches estimates to the higher-rate ground truth using the
configured association policy.

TUM quaternion rounding can move the norm slightly away from one. The loader rejects
deviations above 0.001. The summary counts ground-truth quaternions with deviations
above 0.000001.

The temporary driver input directory contains only `camera.json`, `frames.csv` and
synchronized PNGs. The pipeline uses hard links when possible and copies otherwise.
Only the evaluator receives the reference trajectory. An integration test changes
the reference and verifies that the estimated trajectory stays identical.

> [!IMPORTANT]
> Run trusted drivers only. A separate input directory keeps ground truth out of the
> driver interface but does not restrict the process's access to the filesystem.

## Driver interface

With the environment active and the sample downloaded, run these commands from the
repository root. Use fresh input and output directories.

```bash
python -m spatialbench.rgbd.data prepare data/datasets/freiburg1_desk data/inputs/desk

bash drivers/orb_vo.sh --dataset data/inputs/desk \
  --config configs/algorithms/orb_vo.yaml --output results/manual-orb --seed 42

bash drivers/klt_vo.sh --dataset data/inputs/desk \
  --config configs/algorithms/klt_vo.yaml --output results/manual-klt --seed 42

bash drivers/keyframe_slam.sh --dataset data/inputs/desk \
  --config configs/algorithms/keyframe_slam.yaml --output results/manual-slam --seed 42
```

To register an estimator, add its Bash entry point and parameter file to the
`algorithms` list in [the benchmark configuration](../configs/benchmark.yaml).
The scheduler starts a separate process in the trial output directory and passes
absolute paths for `--dataset`, `--config` and `--output`, plus an integer `--seed`.
The script must wait for the estimator to finish.

| Output | Contract |
| :--- | :--- |
| `trajectory.tum` | Required. Write valid poses only, using RGB timestamps from `frames.csv`. |
| `tracking.csv` | Optional for new drivers. Write one row per input with columns `time,state,inliers,ms` and state `ok` or `lost`. |
| `driver.json` | The built-in drivers record estimator options, counts and timing alongside `tracking.csv`. |
| `online.tum`, `map.ply` | Keyframe SLAM saves its pre-optimization trajectory and sparse point cloud. |

The scheduler also saves runtime measurements, job status, the algorithm configuration,
standard output and standard error. The driver omits poses for lost frames rather than
repeating the last pose.

## Estimators

### ORB-VO

ORB-VO recovers 3D points from registered depth in the last successfully tracked frame.
It matches descriptors to the current image using Hamming distance and a two-neighbor
ratio test. EPnP with RANSAC estimates the camera transform. Levenberg–Marquardt
refinement uses the inliers. The estimator inverts the resulting extrinsic transform
and composes it with the previous world pose.

### KLT-VO

KLT-VO tracks Shi–Tomasi corners from the last valid frame using pyramidal
Lucas–Kanade optical flow in both directions. It rejects tracks outside the image or
above the forward-backward error threshold. It detects fresh corners each frame and
uses the same pose solver as ORB-VO. Neither odometry method maintains a long-term map.

### Keyframe SLAM

The tracker matches landmarks from recent keyframes and solves for camera pose in
world coordinates. If local tracking fails, it tries the last valid frame and can
retrieve earlier keyframes by appearance for relocalization.

Motion, rotation, elapsed frames or successful relocalization can trigger a new
keyframe. Loop candidates must pass checks for temporal separation, inlier count,
distance, angle and geometric consistency. The optimizer fixes the first pose and
combines adjacent and loop edges using weighted translation and rotation-vector
residuals, a soft-L1 loss and sparse least squares. Other frames inherit the rigid
correction of their anchor keyframe. The sparse map uses 2 cm voxels to remove
duplicate points.

All three methods obtain metric scale from depth. A narrow field of view, pure
rotation, motion blur, repeated patterns, missing depth and weak texture can cause
incorrect poses or tracking loss. An accepted loop edge can still be wrong. This
lightweight implementation omits global bundle adjustment, IMU fusion, dense or mesh
reconstruction and online map serving.

## Metrics and coverage

**Absolute trajectory error (ATE).** The summary reports the root mean square position
error in meters after fitting a rigid SE(3) transform over the matched trajectory.
This removes a fixed translation and rotation while preserving scale.

**Relative pose error (RPE).** The default interval is one second on the reference
timeline with a 20 ms endpoint tolerance. Pairs may overlap. No pair spans a gap
longer than 150 ms between matched samples. Translation and rotation RMSE appear in
meters and degrees. JSON also records rotational ATE, distance-normalized drift and,
for Keyframe SLAM, metrics before optimization.

**Shared samples.** For each sequence and repetition, SpatialBench intersects the
reference timestamps from scorable runs. It refits each alignment and evaluates
the same eligible RPE pairs. Missing measurements stay empty and carry warnings
when no valid pairs are available. Each sequence retains its own rows.

**Tracking.** Coverage divides the number of valid estimates by the synchronized
RGB-D pairs delivered to the estimator. Input pairing losses, missing estimates
and unmatched reference timestamps are counted separately. A loss is a contiguous
interval without a valid pose. Recovery time runs from the first lost input to the
next valid estimate. This measures resumed output and cannot confirm relocalization.

## Runtime and reproducibility

| Measure | Definition |
| :--- | :--- |
| Elapsed time | Bash launch through process exit, including input reads, initialization, estimation, final optimization and export. Download, pairing, scoring and reporting are excluded. |
| Frame time | Image reads, feature extraction and tracking. Final graph optimization is excluded. |
| FPS | Synchronized input count divided by elapsed seconds. |
| Real-time factor | Time between the first and last synchronized inputs divided by elapsed time. |
| CPU usage | Sampled process-tree user and system CPU time divided by elapsed time, multiplied by 100. One busy core corresponds to 100%. |
| Peak RSS | Maximum sum of resident memory across the process tree, sampled every 50 ms. Short-lived processes may be missed and shared memory may be counted more than once. |

The default seed is 42. The built-in drivers limit OpenCV and BLAS to one thread.
`results/latest/summary.json` records input hashes, package versions, hardware,
sampling policy and algorithm settings. Hardware, WSL configuration and cache state
can affect timings even with a fixed execution order.

A `SUCCESS` status indicates a pose for every synchronized input. Check the errors
and sample counts before drawing conclusions about accuracy. A single demonstration
sequence cannot establish an overall ranking.

## Dataset credits

The TUM RGB-D sequence is downloaded separately. Follow the dataset's terms and
cite Sturm et al. (2012) when publishing experiments that use it.

- [TUM RGB-D dataset and usage information](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)
- [Camera calibration, depth and trajectory formats](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)
- [A Benchmark for the Evaluation of RGB-D SLAM Systems (IROS 2012)](https://www.cvg.cit.tum.de/_media/spezial/bib/sturm12iros.pdf)
