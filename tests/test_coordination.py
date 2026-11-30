import asyncio
from dataclasses import replace
from types import SimpleNamespace
import unittest

from luna_sonic.adapters import LunaPlanner, SonicExecutor
from luna_sonic.control import Config, Coordinator
from luna_sonic.types import Decision, Mode, Observation, Skill


def observation(seq=0, **changes):
    base = Observation(seq, 10.0 + seq * 0.02, "approach target", 0, 0,
                       (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    return replace(base, **changes)


class ControlledPlanner:
    def __init__(self):
        self.calls = []
        self.future = None

    async def decide(self, obs, feedback):
        self.calls.append((obs, feedback))
        self.future = asyncio.get_running_loop().create_future()
        return await self.future


class Recorder:
    def __init__(self):
        self.commands = []

    async def execute(self, intent, obs):
        self.commands.append(intent)


class CoordinationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.controllers = []

    async def asyncTearDown(self):
        for controller in self.controllers:
            await controller.close()

    def make(self, **options):
        planner, sink = ControlledPlanner(), Recorder()
        controller = Coordinator(planner, sink, Config(**options))
        self.controllers.append(controller)
        return controller, planner, sink

    async def start_and_accept(self, controller, planner):
        await controller.tick(observation())
        await asyncio.sleep(0)
        planner.future.set_result(Decision(Skill.APPROACH, "test"))
        await asyncio.sleep(0)
        return await controller.tick(observation(1))

    async def test_pending_reasoning_does_not_block_new_observations(self):
        c, p, sink = self.make()
        await asyncio.wait_for(c.tick(observation()), timeout=0.2)
        await asyncio.sleep(0)
        await asyncio.wait_for(c.tick(observation(1)), timeout=0.2)
        self.assertFalse(p.future.done())
        self.assertEqual(len(sink.commands), 2)

    async def test_target_change_invalidates_old_request_before_handoff(self):
        c, p, _ = self.make()
        await c.tick(observation())
        await asyncio.sleep(0)
        old = p.future
        intent = await c.tick(observation(1, target_revision=1,
                                          target_position=(0.0, 1.0, 0.0)))
        await asyncio.sleep(0)
        self.assertTrue(old.cancelled())
        self.assertTrue(intent.hold)
        self.assertIsNone(c.active)
        self.assertEqual(len(p.calls), 2)

    async def test_task_change_cannot_execute_previous_goal(self):
        c, p, _ = self.make()
        await self.start_and_accept(c, p)
        intent = await c.tick(observation(2, task_revision=1, task="new target"))
        self.assertTrue(intent.hold)
        self.assertEqual(intent.reason, "no_valid_plan")

    async def test_async_keeps_valid_plan_while_sync_waits(self):
        for mode, expected_hold in ((Mode.FIXED_SYNC, True), (Mode.FIXED_ASYNC, False)):
            c, p, _ = self.make(mode=mode, fixed_interval_s=0.1)
            await self.start_and_accept(c, p)
            intent = await c.tick(observation(10))
            self.assertEqual(intent.hold, expected_hold, mode)

    async def test_blocked_path_overrides_active_plan(self):
        c, p, _ = self.make()
        await self.start_and_accept(c, p)
        intent = await c.tick(observation(2, blocked=True))
        self.assertTrue(intent.hold)
        self.assertEqual(intent.velocity_world, (0.0, 0.0, 0.0))

    async def test_late_plan_rejected_if_robot_moved_too_far(self):
        c, p, _ = self.make()
        await c.tick(observation())
        await asyncio.sleep(0)
        p.future.set_result(Decision(Skill.APPROACH, "test"))
        await asyncio.sleep(0)
        intent = await c.tick(observation(1, robot_position=(0.8, 0.0, 0.0)))
        self.assertTrue(intent.hold)
        self.assertTrue(any(e["event"] == "handoff_rejected" for e in c.events))

    async def test_timeout_recovers_without_accepting_expired_reply(self):
        c, p, _ = self.make(planner_timeout_s=0.1)
        now = [0.0]
        c.clock = lambda: now[0]
        await c.tick(observation())
        await asyncio.sleep(0)
        now[0] = 0.2
        intent = await c.tick(observation(10))
        self.assertTrue(intent.hold)
        self.assertTrue(any(e.get("reason") == "timeout" for e in c.events))
        self.assertIsNotNone(c.pending)

    async def test_planner_error_is_recorded_and_does_not_break_control_loop(self):
        c, p, _ = self.make()
        await c.tick(observation())
        await asyncio.sleep(0)
        p.future.set_exception(RuntimeError("backend failed"))
        await asyncio.sleep(0)
        intent = await c.tick(observation(1))
        self.assertTrue(intent.hold)
        self.assertTrue(any(e["event"] == "request_failed" for e in c.events))

    async def test_local_feedback_changes_direction_only_when_enabled(self):
        results = []
        for enabled in (False, True):
            c, p, _ = self.make(enable_local_correction=enabled)
            await self.start_and_accept(c, p)
            results.append(await c.tick(observation(
                2, target_position=(1.0, 0.1, 0.0), tracking_error=0.08)))
        self.assertEqual(results[0].velocity_world[1], 0.0)
        self.assertGreater(results[1].velocity_world[1], 0.0)

    async def test_event_mode_does_not_call_repeatedly_on_stable_scene(self):
        c, p, _ = self.make()
        await self.start_and_accept(c, p)
        await c.tick(observation(100))
        self.assertEqual(len(p.calls), 1)

    async def test_completion_cancels_pending_and_holds(self):
        c, p, _ = self.make()
        await c.tick(observation())
        await asyncio.sleep(0)
        intent = await c.tick(observation(1, task_complete=True))
        self.assertTrue(intent.hold)
        self.assertIsNone(c.pending)

    async def test_out_of_order_observation_is_rejected(self):
        c, _, _ = self.make()
        await c.tick(observation(2))
        with self.assertRaises(ValueError):
            await c.tick(observation(1))


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_luna_request_and_response_contract_without_network(self):
        captured = {}

        async def create(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(status="completed", output_text=
                                   '{"skill":"approach","rationale":"target visible"}')

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        decision = await LunaPlanner(client).decide(observation(), {"reason": "initial"})
        self.assertEqual(decision.skill, Skill.APPROACH)
        self.assertEqual(captured["model"], "gpt-6-luna")
        self.assertTrue(captured["text"]["format"]["strict"])

    async def test_refusal_or_incomplete_output_cannot_become_plan(self):
        async def create(**kwargs):
            return SimpleNamespace(status="incomplete", output_text="")
        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with self.assertRaises(ValueError):
            await LunaPlanner(client).decide(observation(), {})

    async def test_sonic_integration_requires_reference_and_tracks_observation(self):
        received = []

        class References:
            def build(self, intent, obs):
                return ("reference", obs.seq)

        class Backend:
            def infer(self, inputs):
                return ("joint_targets", inputs)

        class Sink:
            async def send(self, targets, sequence):
                received.append((targets, sequence))

        obs = observation(7)
        c = Coordinator(ControlledPlanner(), Recorder())
        intent = c.command(obs)
        await SonicExecutor(References(), Backend(), Sink()).execute(intent, obs)
        self.assertEqual(received, [(("joint_targets", ("reference", 7)), 7)])
