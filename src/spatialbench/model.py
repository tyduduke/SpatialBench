"""Typed input contracts. Unknown configuration keys are always errors."""

from dataclasses import dataclass, field
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

Name = Annotated[str, Field(min_length=1, pattern=r"^\S.*$")]
Format = Literal["tum", "kitti", "euroc", "csv", "json", "orbslam3-euroc", "openvins", "rtabmap"]
Scale = Literal["metric", "ambiguous"]
Vector = tuple[float, float, float]
Quaternion = tuple[float, float, float, float]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class Extrinsic(Schema):
    target: Name
    translation_m: Vector
    xyzw: Quaternion


class Source(Schema):
    path: Name
    format: Format
    frame: Name | None = None
    world: Name | None = None
    clock: Name | None = None
    scale: Scale | None = None
    times: Name | None = None
    sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    times_sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    unit: Literal["m", "cm", "mm"] = "m"
    direction: Literal["world_from_body", "body_from_world"] = "world_from_body"
    world_axes: str | None = None
    body_axes: str | None = None
    extrinsic: Extrinsic | None = None
    renormalize: bool = False
    metadata: dict[str, JsonValue] = {}


class Policy(Schema):
    association: Literal["nearest", "exact", "interpolate", "frame"] = "nearest"
    tolerance_ns: int = Field(default=20_000_000, ge=0)
    offset_ns: int = Field(default=0, ge=-(2**63), lt=2**63)
    max_gap_ns: int = Field(default=500_000_000, gt=0)
    alignment: Literal["none", "origin", "se3", "sim3"] = "se3"
    fit_first: int | None = Field(default=None, ge=3)
    metrics: tuple[Literal["ate", "rpe"], ...] = ("ate", "rpe")
    interval: Literal["seconds", "frames", "meters"] = "seconds"
    delta: float = Field(default=1, gt=0)
    endpoint_tolerance: float = Field(default=0.02, ge=0)
    max_frame_gap: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def check(self):
        if self.interval == "seconds" and (
            self.delta * 1e9 >= 2**63 or self.endpoint_tolerance * 1e9 >= 2**63
        ):
            raise ValueError("Time interval exceeds nanosecond range")
        if not self.metrics or len(set(self.metrics)) != len(self.metrics):
            raise ValueError("Choose ate, rpe or both once")
        if self.interval == "frames" and self.delta != int(self.delta):
            raise ValueError("Frame delta must be an integer")
        if self.fit_first and self.alignment not in ("se3", "sim3"):
            raise ValueError("fit_first applies to SE(3) and Sim(3) only")
        if self.association == "frame" and self.offset_ns:
            raise ValueError("A time offset cannot be used in frame mode")
        return self


class Dataset(Schema):
    name: Name
    version: Name
    sequence: Name
    source: Name
    license: Name
    sensors: dict[str, JsonValue]
    reference: Source
    quality: str | None = None
    reference_is_schedule: bool = False


class Event(Schema):
    axis: float
    label: Name
    kind: Literal["note", "loss"] = "note"
    recovered: float | None = None

    @model_validator(mode="after")
    def valid_event(self):
        if self.recovered is not None and (self.recovered < self.axis or self.kind != "loss"):
            raise ValueError("Recovery requires a loss with a preceding or equal onset")
        return self


class Run(Schema):
    id: str = Field(pattern="^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
    algorithm: Name
    version: Name
    estimate: Source
    configuration: dict[str, JsonValue] = {}
    environment: dict[str, JsonValue] = {}
    measurements: dict[str, JsonValue] = {}
    events: list[Event] = []


class Suite(Schema):
    schema_version: Literal[1]
    name: Name
    dataset: Dataset
    runs: list[Run] = Field(min_length=1)
    evaluation: Policy

    @model_validator(mode="after")
    def unique(self):
        if len({r.id.lower() for r in self.runs}) != len(self.runs):
            raise ValueError("Run IDs must be unique")
        return self


@dataclass(frozen=True)
class Trajectory:
    positions: np.ndarray
    orientations: np.ndarray
    timestamps_ns: np.ndarray | None
    frame_indices: np.ndarray
    frame: str | None = None
    world: str | None = None
    clock: str | None = None
    scale: Scale | None = None
    metadata: dict = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    states: tuple[str, ...] | None = None
    covariance: np.ndarray | None = None

    def __len__(self):
        return len(self.positions)

    def __post_init__(self):
        for arr in (
            self.positions,
            self.orientations,
            self.timestamps_ns,
            self.frame_indices,
            self.covariance,
        ):
            if arr is not None:
                arr.flags.writeable = False
