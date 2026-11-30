"""Run real API decisions at G1 skill boundaries, with recorded physical feedback.

This first integration pauses simulation time during network requests. It is
not a real-time asynchronous controller or an end-to-end vision/action policy.
"""
import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from ..api_config import APISettings
from .g1_api_planner import G1APIPlanner
from .g1_walk_grasp import WalkGrasp
from .render import png_bytes


def grasp_success(logs):
    hold = [o for o in logs if o['phase'] == 'hold']
    valid = [o['lift'] > .10 and 'world' not in o['contacts']
             and any('thumb' in c for c in o['contacts'])
             and any('index' in c or 'middle' in c for c in o['contacts']) for o in hold]
    return bool(len(valid) >= 50 and np.mean(valid) >= .95)


def observe(sim, stage, logs):
    d = sim.data
    position = d.xpos[sim.object_body]
    distance = float(np.linalg.norm(position[:2] - d.qpos[:2]))
    speed = float(np.linalg.norm(d.qvel[:2]))
    return dict(stage=stage, sim_time_s=float(d.time), robot_position=d.qpos[:3].tolist(),
                object_name='object', object_color='orange', object_position=position.tolist(),
                distance_to_object_xy_m=distance, base_speed_xy_m_s=speed,
                upright=bool(d.qpos[2] > .65),
                ready_to_grasp=bool(stage == 'at_table' and distance < .65 and speed < .15 and d.qpos[2] > .65),
                object_lift_m=float(position[2] - sim.object_start[2]),
                object_contacts=sim.contacts(), grasp_success=grasp_success(logs),
                feedback_source='MuJoCo ground truth plus rendered camera; not vision-only',
                previous_skill_feedback=logs[-1] if logs else None)


def available_skills(observation):
    if observation['stage'] == 'initial' and observation['upright']:
        return ['approach_table', 'hold', 'finish']
    if observation['ready_to_grasp'] and not observation['grasp_success']:
        return ['grasp_object', 'hold', 'finish']
    return ['hold', 'finish']


def capture(sim, renderer, stage):
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation = 105., -20.
    if stage == 'initial':
        camera.lookat[:] = [2.7, 0., .7]
        camera.distance = 7.4
    else:
        camera.lookat[:] = [sim.data.qpos[0] + .25, sim.data.qpos[1], .8]
        camera.distance = 2.4
    renderer.update_scene(sim.data, camera=camera)
    return png_bytes(renderer.render())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument('--env-file', type=Path, default=root / '.env')
    parser.add_argument('--sonic-root', type=Path, default=root.parent / 'SONIC')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--instruction', default='机器人走到桌子旁，抓起桌上的橙色方块并保持。')
    parser.add_argument('--probe-only', action='store_true', help='One actual API decision; execute no robot skill')
    parser.add_argument('--no-images', action='store_true', help='Send only simulator state, explicitly logged')
    args = parser.parse_args()
    try:
        settings = APISettings.load(args.env_file)
    except ValueError as exc:
        print(str(exc))  # Only field names; configuration values are never in this exception.
        return 1
    args.output.mkdir(parents=True, exist_ok=False)
    sim = WalkGrasp(args.sonic_root, [5.4, .1, .8])
    (args.output / 'scene.xml').write_text(sim.xml)
    renderer = None if args.no_images else mujoco.Renderer(sim.model, height=480, width=640)
    planner = G1APIPlanner(settings)
    stage, tick, outcome = 'initial', 0, 'decision_limit'
    decisions, logs, states, actions = [], [], [], []
    started = time.monotonic()
    error = None
    try:
        for index in range(4):
            observation = observe(sim, stage, logs)
            skills = available_skills(observation)
            png = capture(sim, renderer, stage) if renderer else None
            if png:
                (args.output / f'api_observation_{index:02d}.png').write_bytes(png)
            print(f'API request {index+1}: stage={stage}, model={settings.model}', flush=True)
            decision = planner.decide(args.instruction, observation, skills, png)
            record = planner.last_record.copy()
            record['simulation_tick'] = tick
            decisions.append(record)
            (args.output / 'api_decisions.json').write_text(json.dumps(decisions, indent=2, ensure_ascii=False))
            print(json.dumps({'skill': decision.skill, 'rationale': decision.rationale,
                              'latency_s': record['latency_s'], 'response_id': record['response_id']},
                             ensure_ascii=False), flush=True)
            if args.probe_only:
                outcome = 'api_probe_completed'
                break
            if decision.skill in ('hold', 'finish'):
                outcome = 'model_paused' if decision.skill == 'hold' else 'model_finished'
                break
            if decision.skill == 'approach_table':
                stop_tick = len(sim.policy.joints) + 100
                next_stage = 'at_table'
            elif decision.skill == 'grasp_object':
                stop_tick = 1100
                next_stage = 'after_grasp'
            else:
                raise ValueError('Unavailable skill')
            while tick < stop_tick:
                obs = sim.step(tick)
                logs.append(obs)
                states.append(sim.data.qpos.copy())
                actions.append(sim.policy.last_action.copy())
                tick += 1
                if not np.isfinite(sim.data.qpos).all() or sim.data.qpos[2] < .35:
                    raise RuntimeError('Invalid simulation state; stopped')
            stage = next_stage
    except Exception as exc:
        # SDK exception strings can include request content. Never print or save them.
        error = {'type': type(exc).__name__, 'http_status': getattr(exc, 'status_code', None)}
        if planner.last_record is not None:
            (args.output / 'last_api_attempt.json').write_text(json.dumps(planner.last_record, indent=2, ensure_ascii=False))
        outcome = 'error'
        print(json.dumps({'error': error}), flush=True)
    finally:
        if renderer:
            renderer.close()
        planner.close()
    success = grasp_success(logs) and error is None
    result = dict(success=success, outcome=outcome, instruction=args.instruction,
                  api_calls_completed=len(decisions), requested_model=settings.model,
                  simulation_seconds=float(sim.data.time), wall_seconds=time.monotonic()-started,
                  simulation_steps=tick, final=observe(sim, stage, logs), error=error,
                  visual_input=not args.no_images, api_wait_behavior='simulation_paused',
                  execution='API selects skills; SONIC balance/locomotion, scripted IK/finger grasp',
                  limits='Known scene and route, simulator ground truth provided, synchronous skill boundaries')
    np.savez_compressed(args.output / 'trajectory.npz', qpos=np.asarray(states), actions=np.asarray(actions))
    (args.output / 'observations.json').write_text(json.dumps(logs))
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return 0 if success or outcome == 'api_probe_completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
