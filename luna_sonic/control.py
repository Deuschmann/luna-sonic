from __future__ import annotations

import asyncio
from dataclasses import dataclass
import time
from typing import Callable

from .types import (Decision, Executor, Mode, MotionIntent, Observation,
                    Plan, Planner, Skill, distance)


@dataclass(frozen=True)
class Config:
    mode: Mode = Mode.EVENT_ASYNC
    fixed_interval_s: float = 1.0
    min_replan_interval_s: float = 0.1
    planner_timeout_s: float = 10.0
    max_plan_age_s: float = 5.0
    max_handoff_displacement_m: float = 0.5
    local_error: float = 0.05
    replan_error: float = 0.2
    max_speed_m_s: float = 0.2
    max_acceleration_m_s2: float = 0.5
    enable_local_correction: bool = False

    def __post_init__(self) -> None:
        values = (self.fixed_interval_s, self.min_replan_interval_s, self.planner_timeout_s,
                  self.max_plan_age_s, self.max_handoff_displacement_m,
                  self.local_error, self.replan_error, self.max_speed_m_s,
                  self.max_acceleration_m_s2)
        import math
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError("configuration limits must be finite and positive")
        if self.local_error >= self.replan_error:
            raise ValueError("local_error must be smaller than replan_error")


class Coordinator:
    """One control tick never waits for planner completion.

    'sync' baselines issue HOLD while a request is pending. This models waiting
    behavior without freezing the observation/event loop. HOLD here is an intent;
    a physical robot needs its own tested balance/stop controller.
    """

    def __init__(self, planner: Planner, executor: Executor,
                 config: Config = Config(), clock: Callable[[], float] = time.monotonic):
        self.planner, self.executor, self.config = planner, executor, config
        self.clock = clock
        self.active: Plan | None = None
        self.pending: asyncio.Task[Decision] | None = None
        self.request_obs: Observation | None = None
        self.request_id = 0
        self.request_started = 0.0
        self.last_call_capture_s: float | None = None
        self.last_obs: Observation | None = None
        self.previous_velocity = (0.0, 0.0, 0.0)
        self.events: list[dict] = []
        self.needs_replan = False
        self.closed = False

    def log(self, name: str, obs: Observation, **details) -> None:
        self.events.append({"event": name, "observation_seq": obs.seq,
                            "capture_s": obs.timestamp_s,
                            "wall_s": self.clock(), **details})

    async def cancel_pending(self, obs: Observation, reason: str) -> None:
        if self.pending is not None:
            self.pending.cancel()
            # Do not await a remote request in the control loop. Consume its
            # result/exception after cancellation and never let it take over.
            self.pending.add_done_callback(self._consume_cancelled)
            self.pending = None
            self.log("request_discarded", obs, reason=reason)

    @staticmethod
    def _consume_cancelled(task: asyncio.Task) -> None:
        if not task.cancelled():
            task.exception()

    def request(self, obs: Observation, reason: str) -> None:
        self.request_id += 1
        self.request_obs = obs
        self.request_started = self.clock()
        self.last_call_capture_s = obs.timestamp_s
        feedback = {"reason": reason,
                    "active_plan_id": self.active.request_id if self.active else None,
                    "tracking_error": obs.tracking_error,
                    "blocked": obs.blocked,
                    "previous_expected_target": (
                        self.active.source.target_position if self.active else None),
                    "observed_target": obs.target_position}
        self.pending = asyncio.create_task(self.planner.decide(obs, feedback))
        self.needs_replan = False
        self.log("request_started", obs, request_id=self.request_id, reason=reason)

    async def receive(self, obs: Observation) -> None:
        if self.pending is None:
            return
        source = self.request_obs
        assert source is not None
        if (source.task_revision != obs.task_revision or source.task != obs.task
                or source.target_revision != obs.target_revision):
            await self.cancel_pending(obs, "task_or_target_changed")
            self.needs_replan = True
            return
        if self.clock() - self.request_started > self.config.planner_timeout_s:
            await self.cancel_pending(obs, "timeout")
            self.needs_replan = True
            return
        if not self.pending.done():
            return
        task, self.pending = self.pending, None
        try:
            decision = task.result()
            if not isinstance(decision, Decision) or not isinstance(decision.skill, Skill):
                raise ValueError("planner must return a validated Decision")
        except (Exception, asyncio.CancelledError) as error:
            self.log("request_failed", obs, error_type=type(error).__name__)
            self.needs_replan = True
            return
        age = obs.timestamp_s - source.timestamp_s
        moved = distance(source.robot_position, obs.robot_position)
        if age > self.config.max_plan_age_s or moved > self.config.max_handoff_displacement_m:
            self.log("handoff_rejected", obs, age_s=age, displacement_m=moved)
            self.needs_replan = True
            return
        self.active = Plan(self.request_id, source, decision)
        self.log("plan_accepted", obs, request_id=self.request_id,
                 exposed_latency_s=self.clock() - self.request_started)

    def event_reason(self, obs: Observation) -> str | None:
        if self.active is None:
            return "initial_plan"
        if not self.active.matches(obs):
            return "task_or_target_changed"
        if obs.blocked:
            return "path_blocked"
        if obs.tracking_error >= self.config.replan_error:
            return "execution_deviation"
        if obs.timestamp_s - self.active.source.timestamp_s > self.config.max_plan_age_s:
            return "plan_expired"
        if self.needs_replan:
            return "retry_or_realign"
        if self.active.decision.skill == Skill.HOLD and not obs.blocked:
            return "review_hold"
        return None

    def command(self, obs: Observation) -> MotionIntent:
        plan_id = self.active.request_id if self.active else None
        reason = None
        if obs.task_complete:
            reason = "task_complete"
        elif obs.blocked:
            reason = "blocked_transition"
        elif self.pending is not None and not self.config.mode.asynchronous:
            reason = "synchronous_wait"
        elif self.active is None or not self.active.matches(obs):
            reason = "no_valid_plan"
        elif obs.tracking_error >= self.config.replan_error:
            reason = "large_deviation_transition"
        elif obs.timestamp_s - self.active.source.timestamp_s > self.config.max_plan_age_s:
            reason = "plan_expired"
        elif self.active.decision.skill == Skill.HOLD:
            reason = "planner_hold"
        if reason is not None:
            self.previous_velocity = (0.0, 0.0, 0.0)
            return MotionIntent(obs.seq, plan_id, self.previous_velocity, True, reason)

        assert self.active is not None
        local = (self.config.enable_local_correction
                 and obs.tracking_error >= self.config.local_error)
        target = obs.target_position if local else self.active.source.target_position
        delta = tuple(t - p for t, p in zip(target, obs.robot_position))
        length = distance(target, obs.robot_position)
        speed = min(length, self.config.max_speed_m_s)
        desired = tuple(v / length * speed if length > 0 else 0.0 for v in delta)
        # Bound the vector acceleration across ordinary handoffs. A transition
        # HOLD bypasses this interpolation; physical stopping is backend-owned.
        dt = 0.0 if self.last_obs is None else obs.timestamp_s - self.last_obs.timestamp_s
        change = tuple(a - b for a, b in zip(desired, self.previous_velocity))
        norm = sum(v * v for v in change) ** 0.5
        limit = self.config.max_acceleration_m_s2 * dt
        ratio = min(1.0, limit / norm) if norm else 1.0
        velocity = tuple(p + d * ratio for p, d in zip(self.previous_velocity, change))
        self.previous_velocity = velocity
        return MotionIntent(obs.seq, plan_id, velocity, False,
                            "local_correction" if local else "execute_plan")

    async def tick(self, obs: Observation) -> MotionIntent:
        if self.closed:
            raise RuntimeError("coordinator is closed")
        if self.last_obs is not None and (obs.seq <= self.last_obs.seq
                or obs.timestamp_s <= self.last_obs.timestamp_s):
            raise ValueError("observations must advance in sequence and capture time")
        await self.receive(obs)
        if obs.task_complete:
            await self.cancel_pending(obs, "task_complete")
        elif self.pending is None:
            reason = self.event_reason(obs)
            due = (self.last_call_capture_s is None or
                   obs.timestamp_s - self.last_call_capture_s >= self.config.fixed_interval_s)
            cooled_down = (self.last_call_capture_s is None or
                           obs.timestamp_s - self.last_call_capture_s
                           >= self.config.min_replan_interval_s)
            urgent = reason in ("initial_plan", "task_or_target_changed")
            if self.config.mode.event_driven and reason is not None and (urgent or cooled_down):
                self.request(obs, reason)
            elif not self.config.mode.event_driven and due:
                self.request(obs, "fixed_interval")
        intent = self.command(obs)
        await self.executor.execute(intent, obs)
        self.log("command", obs, plan_id=intent.plan_id, hold=intent.hold,
                 reason=intent.reason, velocity_world=intent.velocity_world)
        self.last_obs = obs
        return intent

    async def close(self) -> None:
        if self.pending is not None:
            task, self.pending = self.pending, None
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self.closed = True
