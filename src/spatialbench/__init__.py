"""Public SpatialBench API."""

from .alignment import align_trajectories
from .association import associate_trajectories
from .experiments import compare_runs, evaluate, read_suite
from .io import convert_trajectory, load_trajectory
from .metrics import compute_ate, compute_rpe, statistics
from .model import Dataset, Extrinsic, Policy, Run, Source, Suite, Trajectory
from .reporting import export_results, generate_report
from .validation import validate_trajectory

__all__ = [
    "Dataset",
    "Extrinsic",
    "Policy",
    "Run",
    "Source",
    "Suite",
    "Trajectory",
    "align_trajectories",
    "associate_trajectories",
    "compare_runs",
    "compute_ate",
    "compute_rpe",
    "convert_trajectory",
    "evaluate",
    "export_results",
    "generate_report",
    "load_trajectory",
    "read_suite",
    "statistics",
    "validate_trajectory",
]
