"""Compare fixed, local vision, and GPT contact updates on the same G1 rollout."""

import argparse
import base64
import json
import math
from pathlib import Path
import time

import cv2
import mujoco
import numpy as np

from ..api_config import APISettings
from .g1_api_planner import G1APIPlanner
from .hmg_benchmark import request_with_retry, safe_error_chain, write_json
from .hmg_two_experts import ActionExpert, COLORS, Episode, MovementExpert, locate, project, validate
from .render import png_bytes
from .software_render import select_software_egl


TASK = '02_push_button'


class ContactRouter(G1APIPlanner):
    def refine(self, before, latest, old_pixel, state, allow_reapproach=False):
        payload = {'task': 'Press the red button. The right hand is approaching the panel.',
                   'previous_target_pixel_xy': old_pixel, 'proprioception': state}
        self.last_record = {'input': payload}
        pixel = {'type': ['array', 'null'], 'items': {'type': 'number'},
                 'minItems': 2, 'maxItems': 2}
        fields = {'pixel_xy': pixel, 'reason': {'type': 'string'}}
        instructions = ('You supervise contact for a simulated G1 robot. The first head-camera image '
                        'is before the last checkpoint, the second is the current view. '
                        'Confirm or update the center of the red circular button in the SECOND image. '
                        'Return normalized [x,y] in [0,1000], with the top-left origin. '
                        'If the red face is not visible, return null. Briefly explain the choice. ')
        if allow_reapproach:
            fields['next_step'] = {'type': 'string', 'enum': ['press', 'reapproach']}
            instructions += ('Choose reapproach if the approaching hand blocks a substantial part '
                             'of the red button, so the robot can adjust its stance and look again. '
                             'Choose press if the red button is clearly visible without an obstructed approach.')
        else:
            instructions += 'The target will be refreshed before the press without changing the hand or stroke.'
        images = [
            {'type': 'input_image', 'image_url': 'data:image/png;base64,' + base64.b64encode(image).decode()}
            for image in (before, latest)
        ]
        started = time.monotonic()
        response = self.client.responses.create(
            model=self.model, store=False, max_output_tokens=650, reasoning={'effort': 'low'},
            instructions=instructions,
            input=[{'role': 'user', 'content': [
                {'type': 'input_text', 'text': json.dumps(payload, allow_nan=False)}, *images]}],
            text={'format': {'type': 'json_schema', 'name': 'refresh_contact_pixel', 'strict': True,
                             'schema': {'type': 'object', 'properties': fields, 'required': list(fields),
                                        'additionalProperties': False}}})
        usage = getattr(response, 'usage', None)
        self.last_record.update(model=response.model, latency_s=time.monotonic() - started,
                                usage=usage.model_dump() if usage else None, status=response.status)
        if response.status != 'completed' or not response.output_text:
            raise ValueError('GPT did not complete the contact update')
        result = json.loads(response.output_text)
        point = result['pixel_xy']
        if point is not None and (len(point) != 2 or not all(math.isfinite(v) and 0 <= v <= 1000 for v in point)):
            raise ValueError('Contact update lies outside the camera image')
        self.last_record['output'] = result
        return result


def shift_panel(robot, shift_y):
    if shift_y == 0.:
        return [0., 0., 0.]
    model, data = robot.model, robot.data
    panel = robot.objects['control_panel']
    parent = model.body_parentid[panel]
    start = data.xpos[panel].copy()
    model.body_pos[panel] += data.xmat[parent].reshape(3, 3).T @ [0., shift_y, 0.]
    mujoco.mj_forward(model, data)
    displacement = data.xpos[panel] - start
    np.testing.assert_allclose(displacement, [0., shift_y, 0.], atol=1e-8)
    return displacement.tolist()


def target_at(frame, point, old_target, radius):
    if point is None or not all(0 <= v <= 1000 for v in point):
        return None
    estimate = locate(frame, point, 'red', radius)
    if estimate is None or np.linalg.norm(estimate - old_target) > .16:
        return None
    return estimate


def visible_red_pixels(frame, target):
    height, width = frame.rgb.shape[:2]
    x, y = np.rint(np.asarray(project(frame, target)) * [width - 1, height - 1] / 1000).astype(int)
    top, bottom = np.clip([y - 25, y + 26], 0, height)
    left, right = np.clip([x - 25, x + 26], 0, width)
    patch = frame.rgb[top:bottom, left:right]
    if not patch.size:
        return 0
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    red = sum(cv2.countNonZero(cv2.inRange(hsv, lo, hi)) for lo, hi in COLORS['red'])
    return red


def run(args):
    root = Path(__file__).resolve().parents[2]
    select_software_egl()
    from .hmg_suite import HMGTaskSonic

    # Reuse both real GPT decisions from the successful nominal video.
    plan = root / 'docs/results/hmg_two_experts_20261202/button/result.json'
    move, act = [row['goal'] for row in json.loads(plan.read_text())['requests']]
    act['stroke_m'][0] += args.stroke_add_m
    validate(move, 'move')
    validate(act, 'action')
    source = root.parent / 'humanoidmimicgen/external/source_demo/datasets' / TASK / 'demo.hdf5'
    robot = HMGTaskSonic(TASK, root.parent / 'SONIC', source)
    button = robot.model.joint('control_panel_button_z').qposadr[0]
    trace = []
    episode = Episode(robot, args.output, args.video, frame_stride=10, max_seconds=22.,
                      on_tick=lambda: trace.append(float(-robot.data.qpos[button])))
    progress = {'api_calls_started': 0, 'api_calls_completed': 0, 'network_errors': []}
    checkpoint, error, router, redactions = {}, None, None, ()
    restage = None
    started = time.monotonic()

    def update(target):
        nonlocal restage
        before = episode.sensors.capture()
        before_png = png_bytes(before.rgb)
        (args.output / 'before_shift.png').write_bytes(before_png)
        displacement = shift_panel(robot, args.shift_y)
        latest = episode.sensors.capture() if args.shift_y else before
        latest_png = png_bytes(latest.rgb)
        (args.output / 'before_contact.png').write_bytes(latest_png)
        old_pixel = project(latest, target)
        checkpoint.update(time_s=robot.tick / 50, panel_shift_m=displacement, previous_pixel_xy=old_pixel,
                          old_target_estimate_m=target.tolist(), press_before_m=float(-robot.data.qpos[button]))
        retry_approach = args.mode == 'visual_reapproach'
        if args.mode == 'fixed':
            point, estimate = None, None
        elif args.mode in ('visual', 'visual_reapproach', 'visual_recovery'):
            point = old_pixel
            estimate = target_at(latest, point, target, radius=110)
        else:
            decision = request_with_retry(
                lambda: router.refine(before_png, latest_png, old_pixel, episode.sensors.proprioception(),
                                      allow_reapproach=args.mode == 'gpt_recovery'),
                progress, max_requests=2, retries=1, redactions=redactions,
                on_progress=lambda: write_json(args.output / 'api_progress.json', progress))
            point = decision['pixel_xy']
            retry_approach = decision.get('next_step') == 'reapproach'
            # Narrow snapping keeps the GPT selection separate from the local search.
            estimate = target_at(latest, point, target, radius=27)
            if estimate is None and retry_approach:
                estimate = target_at(latest, old_pixel, target, radius=110)
        goal = target if estimate is None else estimate
        checkpoint.update(request_pixel_xy=point, accepted_update=estimate is not None,
                          goal_delta_m=(goal - target).tolist(),
                          goal_pixel_xy=project(latest, goal))
        if args.mode == 'visual_recovery' and estimate is not None:
            before_count = visible_red_pixels(before, target)
            after_count = visible_red_pixels(latest, estimate)
            checkpoint.update(red_pixels_before=before_count, red_pixels_after=after_count)
            retry_approach = before_count > 0 and after_count < .65 * before_count
        if retry_approach and np.linalg.norm((goal - target)[:2]) >= .035:
            restage = goal, goal - target
            return None
        return goal

    try:
        if args.mode in ('gpt', 'gpt_recovery'):
            settings = APISettings.load(root / '.env')
            redactions = (settings.api_key,)
            router = ContactRouter(settings)
        heading = episode.sensors.body().heading
        target = locate(episode.sensors.capture(), move['pixel_xy'], move['color'])
        if target is None:
            raise ValueError('Cannot locate the recorded approach target')
        MovementExpert().execute(move, target, heading, episode)
        target = locate(episode.sensors.capture(), act['pixel_xy'], act['color'])
        if target is None:
            raise ValueError('Cannot locate the recorded pre-action target')
        ActionExpert().execute(act, target, heading, episode, before_contact=update)
        if restage is not None:
            estimated, change = restage
            base = episode.sensors.body().base
            goal = base.copy()
            goal[:2] += change[:2]
            execution = MovementExpert().travel(goal, heading, episode, tolerance=.025)
            current = episode.sensors.capture()
            (args.output / 'after_reapproach.png').write_bytes(png_bytes(current.rgb))
            updated = target_at(current, project(current, estimated), estimated, radius=55)
            checkpoint['reapproach'] = {'execution': execution,
                                         'base_delta_m': (episode.sensors.body().base - base).tolist(),
                                         'second_update': updated is not None}
            ActionExpert().execute(act, estimated if updated is None else updated, heading, episode)
    except Exception as exc:
        error = safe_error_chain(exc, redactions)[0]
    finally:
        if router is not None:
            router.close()
        episode.close()

    success = [i / 50 for i, value in enumerate(episode.scores, 1) if value]
    result = {'mode': args.mode, 'shift_y_m': args.shift_y, 'forward_stroke_m': act['stroke_m'][0],
              'seed': robot.seed, 'error': error,
              'initial_plan_source': str(plan.relative_to(root)), 'simulation_s': len(trace) / 50,
              'wall_s': time.monotonic() - started, 'any_success': bool(success),
              'final_success': bool(episode.scores and episode.scores[-1]),
              'first_success_s': success[0] if success else None,
              'success_frames': len(success), 'peak_press_m': max(trace, default=None),
              'final_press_m': trace[-1] if trace else None, 'checkpoint': checkpoint, **progress,
              'gpt': None if router is None else router.last_record, 'stages': episode.traces}
    write_json(args.output / 'result.json', result)
    write_json(args.output / 'button_trace.json', trace)
    print(json.dumps({k: v for k, v in result.items() if k not in ('gpt', 'stages')}), flush=True)
    return int(error is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('fixed', 'visual', 'gpt', 'visual_reapproach',
                                           'visual_recovery', 'gpt_recovery'), required=True)
    parser.add_argument('--shift-y', type=float, default=0., help='Panel displacement in metres after pre-contact')
    parser.add_argument('--stroke-add-m', type=float, default=0., help='Extra forward stroke in metres')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    if not -.10 <= args.shift_y <= .10 or not 0. <= args.stroke_add_m <= .03:
        parser.error('Panel shift or additional stroke is outside the diagnostic range')
    args.output.mkdir(parents=True, exist_ok=False)
    return run(args)


if __name__ == '__main__':
    raise SystemExit(main())
