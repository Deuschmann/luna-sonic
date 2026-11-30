"""Luna chooses bounded motion goals; native SONIC generates body actions."""
import argparse
import base64
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from ..api_config import APISettings
from .g1_api_planner import G1APIPlanner
from .render import png_bytes
from .sonic_native import NativeSonic


@dataclass(frozen=True)
class MotionDecision:
    mode: str
    speed: float
    movement_yaw: float
    facing_yaw: float
    height: float
    seconds: float
    left_grasp_position: list | None
    left_wrist_quaternion: list | None
    left_hand_closure: float
    done: bool
    rationale: str

    @classmethod
    def parse(cls, text):
        value = json.loads(text)
        if not isinstance(value, dict) or set(value) != set(cls.__dataclass_fields__):
            raise ValueError('Invalid native motion fields')
        if value['mode'] not in ('idle', 'slow_walk', 'walk', 'squat'):
            raise ValueError('Unsupported native mode')
        bounds = {'speed': (0., .65), 'movement_yaw': (-math.pi, math.pi),
                  'facing_yaw': (-math.pi, math.pi), 'height': (.55, .80),
                  'seconds': (.2, 4.), 'left_hand_closure': (0., 1.)}
        for name, (lo, hi) in bounds.items():
            x = value[name]
            if type(x) not in (int, float) or not math.isfinite(x) or not lo <= x <= hi:
                raise ValueError('Motion parameter outside supported range: '+name)
        if value['mode'] in ('idle', 'squat') and value['speed'] != 0:
            raise ValueError('Stationary modes require speed zero')
        if value['mode'] in ('walk', 'slow_walk') and value['speed'] <= 0:
            raise ValueError('Use idle to stop; planner zero speed selects default walking speed')
        pos, quat = value['left_grasp_position'], value['left_wrist_quaternion']
        if (pos is None) != (quat is None):
            raise ValueError('Hand position and quaternion must be specified together')
        if pos is not None:
            for vector, length in ((pos, 3), (quat, 4)):
                if not isinstance(vector, list) or len(vector) != length or any(
                        type(x) not in (int, float) or not math.isfinite(x) for x in vector):
                    raise ValueError('Invalid hand target')
            if max(abs(pos[0]), abs(pos[1])) > 10 or not .35 <= pos[2] <= 1.6:
                raise ValueError('Hand target outside simulation workspace')
            if not np.isclose(np.linalg.norm(quat), 1., atol=.01):
                raise ValueError('Hand quaternion is not normalized')
            value['left_wrist_quaternion'] = (np.asarray(quat)/np.linalg.norm(quat)).tolist()
        if type(value['done']) is not bool or not isinstance(value['rationale'], str) or len(value['rationale']) > 4000:
            raise ValueError('Invalid completion or rationale')
        return cls(**value)

    def planner_command(self):
        mode = {'idle': 0, 'slow_walk': 1, 'walk': 2, 'squat': 4}[self.mode]
        movement = (math.cos(self.movement_yaw), math.sin(self.movement_yaw), 0.) if self.speed else (0., 0., 0.)
        return (mode, self.speed, movement, (math.cos(self.facing_yaw), math.sin(self.facing_yaw), 0.),
                self.height if mode == 4 else -1.)


class NativeAPIPlanner(G1APIPlanner):
    def decide(self, instruction, observation, history, png):
        properties = {k: {'type': 'number'} for k in ('speed', 'movement_yaw', 'facing_yaw', 'height', 'seconds', 'left_hand_closure')}
        properties.update(mode={'type': 'string', 'enum': ['idle', 'slow_walk', 'walk', 'squat']},
                          left_grasp_position={'type': ['array', 'null'], 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3},
                          left_wrist_quaternion={'type': ['array', 'null'], 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4},
                          done={'type': 'boolean'}, rationale={'type': 'string'})
        schema = dict(type='object', properties=properties, required=list(properties), additionalProperties=False)
        payload = dict(task=instruction, observation=observation, previous_decisions=history[-8:])
        content = [{'type': 'input_text', 'text': json.dumps(payload, ensure_ascii=False, allow_nan=False)}]
        if png:
            content.append({'type': 'input_image', 'image_url': 'data:image/png;base64,'+base64.b64encode(png).decode(), 'detail': 'auto'})
        self.last_record = dict(request=payload, requested_model=self.model, visual_input=bool(png))
        started = time.monotonic()
        response = self.client.responses.create(
            model=self.model, store=False, max_output_tokens=1800, reasoning={'effort': 'low'},
            instructions=(
                'You are the decision layer of a simulated G1 humanoid. SONIC handles ALL 29 body joints. '
                'Output native motion GOALS, never code, joint angles, or a named scripted grasp skill. '
                'Each decision runs for seconds (0.2..4) then you receive a new image and ground-truth state. '
                'World coordinates: x forward, y left, z up; angles in radians [-pi,pi]. '
                'mode idle stops, slow_walk/walk move at speed (0<speed<=0.65 m/s); idle/squat require speed=0. '
                'movement_yaw sets movement direction; facing_yaw sets body facing separately. '
                'height 0.55..0.8 m is used only for squat; otherwise set 0.79. '
                'The planner has acceleration/deceleration lag. Actual motion must be checked from feedback. '
                'left_grasp_position is a world xyz target for the left grasp center; left_wrist_quaternion '
                'is world wxyz orientation. Set BOTH null for natural planner arm motion. '
                'With a hand target, SONIC teleop tracks it; there is NO arm IK or joint overwrite. '
                'Hand goal slew limit is 0.08 m/s, so allow enough time for reaching. '
                'Quaternion [0.70710678,0.70710678,0,0] means palm down with fingers along +x. '
                'left_hand_closure 0=open, 1=closed drives the SEPARATE finger servo channel, not the SONIC decoder. '
                'For the small orange box, aim the grasp center at its center before closing. '
                'Use observed hand position/orientation, not just the commanded goal, to judge alignment. '
                'The object is near the front edge of a solid table. Avoid crossing through tabletop; '
                'approach with the hand above the object, then descend. Keep feet outside the table. '
                'For reachability stand about 0.35..0.45 m behind the object and about 0.15..0.22 m to its right (negative y). '
                'Retain hand target while closing/lifting; setting null releases its tracking. '
                'Numeric observations are simulator ground truth, not image-derived. '
                'done=true stops the episode; only declare task success when physical feedback verifies it. '
                'If progress stalls, adjust the goal based on feedback or stop honestly. '
                'Give a short Chinese rationale.'),
            input=[{'role': 'user', 'content': content}],
            text={'format': {'type': 'json_schema', 'name': 'sonic_motion_goal', 'strict': True, 'schema': schema}})
        usage = getattr(response, 'usage', None)
        self.last_record.update(latency_s=time.monotonic()-started, response_id=response.id,
                                response_model=response.model, request_id=getattr(response, '_request_id', None),
                                status=response.status, usage=usage.model_dump() if usage else None)
        if response.status != 'completed' or not response.output_text:
            raise ValueError('No completed API motion decision')
        decision = MotionDecision.parse(response.output_text)
        self.last_record['decision'] = asdict(decision)
        return decision


def capture(sim, renderer):
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation = 105., -20.
    camera.lookat[:] = [sim.data.qpos[0]+.5, 0., .8]
    camera.distance = max(2.6, 2.5+sim.object_start[0]-sim.data.qpos[0])
    renderer.update_scene(sim.data, camera=camera)
    return png_bytes(renderer.render())


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sonic-root', type=Path, default=root.parent/'SONIC')
    parser.add_argument('--env-file', type=Path, default=root/'.env')
    parser.add_argument('--instruction', default='走到桌边，用左手抓起橙色方块，抬高至少10厘米并稳定保持。')
    parser.add_argument('--max-decisions', type=int, default=24)
    parser.add_argument('--max-seconds', type=float, default=60.)
    parser.add_argument('--object', type=float, nargs=3, default=[2., .1, .8])
    parser.add_argument('--no-images', action='store_true')
    args = parser.parse_args()
    settings = APISettings.load(args.env_file)
    args.output.mkdir(parents=True, exist_ok=False)
    sim = NativeSonic(args.sonic_root, args.object)
    (args.output/'scene.xml').write_text(sim.xml)
    renderer = None if args.no_images else mujoco.Renderer(sim.model, height=480, width=640)
    planner = NativeAPIPlanner(settings)
    decisions, logs, states, actions, targets = [], [], [], [], []
    error, outcome, stable_hold = None, 'decision_limit', 0
    started = time.monotonic()
    try:
        for index in range(args.max_decisions):
            observation = sim.observe()
            observation.update(stable_grasp_seconds=stable_hold/50,
                               source='MuJoCo ground truth and rendered camera',
                               table_front_x=float(sim.object_start[0]-.06),
                               table_top_z=float(sim.object_start[2]-.025),
                               remaining_simulation_seconds=args.max_seconds-sim.data.time)
            png = capture(sim, renderer) if renderer else None
            if png:
                (args.output/f'api_observation_{index:02d}.png').write_bytes(png)
            print(f'Luna native decision {index+1}, sim={sim.data.time:.2f}s', flush=True)
            decision = planner.decide(args.instruction, observation, [r['decision'] for r in decisions], png)
            record = planner.last_record.copy()
            record['simulation_tick'] = sim.tick
            decisions.append(record)
            (args.output/'api_decisions.json').write_text(json.dumps(decisions, indent=2, ensure_ascii=False))
            print(json.dumps(asdict(decision), ensure_ascii=False), flush=True)
            if decision.done:
                outcome = 'model_finished'
                break
            for _ in range(round(decision.seconds*50)):
                obs = sim.step(decision.planner_command(), decision.left_grasp_position,
                               decision.left_wrist_quaternion, decision.left_hand_closure)
                obs['phase'] = decision.mode if decision.left_grasp_position is None else 'hand_target'
                obs['decision_index'] = index
                held = obs['lift'] > .1 and 'world' not in obs['contacts'] and any('thumb' in c for c in obs['contacts']) and any('index' in c or 'middle' in c for c in obs['contacts'])
                stable_hold = stable_hold+1 if held else 0
                logs.append(obs); states.append(sim.data.qpos.copy())
                actions.append(sim.policy.last_action.copy()); targets.append(sim.last_targets.copy())
                if sim.tick >= round(args.max_seconds*50):
                    outcome = 'simulation_limit'
                    break
            print(json.dumps({'feedback':sim.observe(), 'stable_grasp_seconds':stable_hold/50},ensure_ascii=False),flush=True)
            if outcome == 'simulation_limit':
                break
    except Exception as exc:
        error = {'type':type(exc).__name__, 'http_status':getattr(exc, 'status_code', None)}
        outcome = 'error'
        print(json.dumps({'error':error}),flush=True)
        if planner.last_record:
            (args.output/'last_api_attempt.json').write_text(json.dumps(planner.last_record,indent=2,ensure_ascii=False))
    finally:
        if renderer: renderer.close()
        planner.close()
        np.savez_compressed(args.output/'trajectory.npz',qpos=np.asarray(states),actions=np.asarray(actions),body_targets=np.asarray(targets))
        (args.output/'observations.json').write_text(json.dumps(logs))
        (args.output/'planner_calls.json').write_text(json.dumps(sim.planner.records,indent=2))
    result = dict(success=bool(stable_hold>=50 and error is None),outcome=outcome,error=error,
                  instruction=args.instruction,api_calls_completed=len(decisions),model=settings.model,
                  simulation_seconds=float(sim.data.time),wall_seconds=time.monotonic()-started,
                  final=sim.observe(),stable_grasp_seconds=stable_hold/50,planner_calls=len(sim.planner.records),
                  motion_source='Native SONIC V2 planner ONNX, online; no recorded motion clip',
                  body_control='All 29 targets from SONIC encoder/decoder; no IK, no target overwrite',
                  finger_control='Separate scalar closure servo, explicitly commanded by Luna',
                  api_wait_behavior='simulation_paused',visual_input=not args.no_images)
    (args.output/'result.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)
    return 0 if result['success'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
