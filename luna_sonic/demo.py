"""Offline synthetic event stream; no physics, model inference, API or hardware."""
import argparse
import asyncio
import json
import time

from .control import Config, Coordinator
from .types import Decision, Mode, Observation, Skill


class DemoPlanner:
    async def decide(self, obs, feedback):
        await asyncio.sleep(0.08)  # Artificial upper-layer response delay.
        return Decision(Skill.HOLD if obs.blocked else Skill.APPROACH,
                        "Offline scripted decision; not GPT output")


class RecordingExecutor:
    def __init__(self):
        self.commands = []

    async def execute(self, intent, obs):
        self.commands.append(intent)


async def run(mode: Mode, local_correction: bool) -> None:
    executor = RecordingExecutor()
    coordinator = Coordinator(DemoPlanner(), executor,
                              Config(mode=mode, fixed_interval_s=0.2,
                                     enable_local_correction=local_correction))
    try:
        for i in range(35):
            obs = Observation(
                seq=i, timestamp_s=time.monotonic(), task="approach the target",
                task_revision=0, target_revision=int(i >= 12),
                robot_position=(0.0, 0.0, 0.0),
                target_position=(1.0, 0.0, 0.0) if i < 12 else (0.0, 1.0, 0.0),
                tracking_error=0.08 if 22 <= i < 25 else 0.0,
                blocked=27 <= i < 30, task_complete=i == 34)
            await coordinator.tick(obs)
            await asyncio.sleep(0.02)
    finally:
        await coordinator.close()
    for event in coordinator.events:
        print(json.dumps(event, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=[m.value for m in Mode], default="event_async")
    parser.add_argument("--local-correction", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(Mode(args.mode), args.local_correction))
