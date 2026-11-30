"""Run one configurable physical grasp episode, optionally with model planning."""
from dataclasses import asdict
from pathlib import Path
import argparse
import json
import os
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene')
    parser.add_argument('--output', default='runs/arm_grasp')
    parser.add_argument('--render', action='store_true', help='save RGB frames; requires OpenGL/EGL')
    parser.add_argument('--planner', choices=['scripted', 'openai'], default='scripted')
    parser.add_argument('--model', help='explicit API model ID, or set LUNA_MODEL')
    parser.add_argument('--instruction', default='抓起桌面上的橙色方块并保持。')
    args = parser.parse_args()
    if args.render:
        os.environ.setdefault('MUJOCO_GL', 'egl')
    from .arm import ArmSimulation
    from .scene import SceneConfig
    from .render import FrameRecorder
    from .planner import GraspDecision, OpenAIGraspPlanner

    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    sim = ArmSimulation(SceneConfig.load(args.scene) if args.scene else SceneConfig())
    (folder / 'scene.xml').write_text(sim.xml)
    (folder / 'scene.json').write_text(json.dumps(asdict(sim.config), indent=2))
    recorder = None
    planner = None
    try:
        if args.render:
            recorder = FrameRecorder(sim, folder / 'frames')
            recorder(sim)
        if args.planner == 'openai':
            planner = OpenAIGraspPlanner(args.model)
            decision = planner.decide(args.instruction, sim.observe(),
                                      recorder.capture(sim) if recorder else None)
        else:
            decision = GraspDecision('grasp', 'object', 'scripted grasp validation')
        if decision.skill == 'grasp':
            result = sim.grasp(callback=recorder)
        else:
            result = {'success': False, 'outcome': 'hold',
                      'final_observation': sim.advance(.1, callback=recorder)}
        result['planner'] = args.planner
        result['decision'] = asdict(decision)
        result['visual_input'] = bool(args.planner == 'openai' and recorder)
        if recorder:
            (folder / 'final.png').write_bytes(recorder.capture(sim))
            (folder / 'frames.json').write_text(json.dumps(recorder.frames, indent=2))
        (folder / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(json.dumps({'success': result['success'], 'decision': asdict(decision),
                          'final_observation': result['final_observation'],
                          'output': str(folder.resolve())}, indent=2, ensure_ascii=False))
        return 0 if result['success'] else 2
    except Exception as exc:
        # SDK error text can contain request details: record only its type.
        result = {'success': False, 'outcome': 'error', 'error_type': type(exc).__name__,
                  'final_observation': sim.observe()}
        (folder / 'result.json').write_text(json.dumps(result, indent=2))
        print(f'Episode failed: {type(exc).__name__}; see {folder / "result.json"}', file=sys.stderr)
        return 1
    finally:
        if recorder:
            recorder.close()
        if planner:
            planner.close()


if __name__ == '__main__':
    raise SystemExit(main())
