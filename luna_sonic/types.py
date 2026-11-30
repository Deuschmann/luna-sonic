from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
from typing import Protocol

Vec3 = tuple[float, float, float]


def distance(a: Vec3, b: Vec3) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class Skill(str, Enum):
    APPROACH = "approach"
    HOLD = "hold"


class Mode(str, Enum):
    FIXED_SYNC = "fixed_sync"
    FIXED_ASYNC = "fixed_async"
    EVENT_SYNC = "event_sync"
    EVENT_ASYNC = "event_async"

    @property
    def event_driven(self) -> bool:
        return self in (Mode.EVENT_SYNC, Mode.EVENT_ASYNC)

    @property
    def asynchronous(self) -> bool:
        return self in (Mode.FIXED_ASYNC, Mode.EVENT_ASYNC)


@dataclass(frozen=True)
class Observation:
    seq: int
    timestamp_s: float  # Monotonic capture time, shared clock within a run.
    task: str
    task_revision: int
    target_revision: int  # Perception/task layer increments on a target change.
    robot_position: Vec3
    target_position: Vec3
    tracking_error: float = 0.0
    blocked: bool = False
    task_complete: bool = False

    def __post_init__(self) -> None:
        numbers = (*self.robot_position, *self.target_position,
                   self.timestamp_s, self.tracking_error)
        if len(self.robot_position) != 3 or len(self.target_position) != 3:
            raise ValueError("positions must have three coordinates")
        if not all(math.isfinite(v) for v in numbers):
            raise ValueError("observation contains non-finite values")
        if min(self.seq, self.task_revision, self.target_revision) < 0:
            raise ValueError("sequence and revisions must be nonnegative")
        if self.tracking_error < 0:
            raise ValueError("tracking_error must be nonnegative")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Decision:
    skill: Skill
    rationale: str


@dataclass(frozen=True)
class Plan:
    request_id: int
    source: Observation
    decision: Decision

    def matches(self, obs: Observation) -> bool:
        return (self.source.task_revision == obs.task_revision
                and self.source.task == obs.task
                and self.source.target_revision == obs.target_revision)


@dataclass(frozen=True)
class MotionIntent:
    """World-frame intent for a future reference provider, NOT SONIC input tokens."""

    observation_seq: int
    plan_id: int | None
    velocity_world: Vec3
    hold: bool
    reason: str


class Planner(Protocol):
    async def decide(self, obs: Observation, feedback: dict) -> Decision: ...


class Executor(Protocol):
    async def execute(self, intent: MotionIntent, obs: Observation) -> None: ...
