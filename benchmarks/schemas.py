"""Pydantic v2 schemas for UltiBench v0.3 subprocess parsing and result serialization."""
from __future__ import annotations

from pydantic import BaseModel, Field


class HardwareInfo(BaseModel):
    os: str
    arch: str
    cpu_model: str = "unknown"
    cpu_quota_vcpus: int = 8
    host_logical_cpus: int | None = None
    gpu: str
    mujoco_version: str
    isaacsim_version: str = "6.2.0.0"


class MitPushLine(BaseModel):
    final_x: float
    final_y: float
    final_theta: float
    min_gap_m: float
    median_contact_gap_m: float
    steps_per_sec: float
    wall_ms: float = Field(ge=0.0, lt=5000.0)

    @classmethod
    def from_stdout_line(cls, line: str) -> MitPushLine:
        vals = [float(x) for x in line.split()]
        if len(vals) < 7:
            raise ValueError(f"Expected 7 floats in mit_push output (incl. median_contact_gap_m), got {len(vals)}: {line!r}")
        return cls(
            final_x=vals[0],
            final_y=vals[1],
            final_theta=vals[2],
            min_gap_m=vals[3],
            median_contact_gap_m=vals[4],
            steps_per_sec=vals[5],
            wall_ms=vals[6],
        )


class GripperReplayLine(BaseModel):
    wall_ms: float
    openings: list[float]

    @classmethod
    def from_stdout_line(cls, line: str) -> GripperReplayLine:
        vals = [float(x) for x in line.split()]
        if len(vals) < 2:
            raise ValueError(f"Expected wall_ms + openings in gripper_replay output: {line!r}")
        return cls(wall_ms=vals[0], openings=vals[1:])


class InsertionReplayLine(BaseModel):
    wall_ms: float
    min_gap_m: float
    samples_xy_z_fz: list[tuple[float, float, float, float]]

    @classmethod
    def from_stdout_line(cls, line: str) -> InsertionReplayLine:
        vals = [float(x) for x in line.split()]
        if len(vals) < 6 or (len(vals) - 2) % 4 != 0:
            raise ValueError(f"Malformed insertion_replay output ({len(vals)} floats)")
        body = vals[2:]
        samples = [
            (body[i], body[i + 1], body[i + 2], body[i + 3])
            for i in range(0, len(body), 4)
        ]
        return cls(wall_ms=vals[0], min_gap_m=vals[1], samples_xy_z_fz=samples)


class BiaxialElastomerLine(BaseModel):
    wall_ms: float
    forces_xy: list[tuple[float, float]]

    @classmethod
    def from_stdout_line(cls, line: str) -> BiaxialElastomerLine:
        vals = [float(x) for x in line.split()]
        if len(vals) < 3 or (len(vals) - 1) % 2 != 0:
            raise ValueError(f"Malformed biaxial_elastomer output ({len(vals)} floats)")
        body = vals[1:]
        forces = [(body[i], body[i + 1]) for i in range(0, len(body), 2)]
        return cls(wall_ms=vals[0], forces_xy=forces)


class TrialResult(BaseModel):
    category: str
    id: str
    wall_ms: float = Field(ge=0.0)
    similarity_pct: float = Field(ge=0.0, le=100.0)


class CategorySummary(BaseModel):
    n: int = Field(ge=1)
    sim_pct: float
    median_ms: float


class ProfileAggregate(BaseModel):
    macro_sim_pct: float
    median_ms: float
    mean_ms: float
    per_cat: dict[str, CategorySummary]
