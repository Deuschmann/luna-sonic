"""Run the trained HMG expert pair with manual, camera-based routing."""

import argparse
from collections import deque
from dataclasses import replace
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .hmg_ego_pick import CAMERA
from .hmg_learned_experts import ExpertNetwork, FINGERS, TASK_ORDER, image_tensor
from .hmg_tasks import TASKS
from .hmg_two_experts import PostureDecision, hand_command
from .software_render import select_software_egl


CHUNK_USED = 2
TICKS_PER_STEP = 5


class LearnedExpert:
    def __init__(self, checkpoint, expert):
        self.params = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if self.params['expert'] != expert or self.params['tasks'] != list(TASK_ORDER):
            raise ValueError(f'Checkpoint does not match {expert} interface')
        self.network = ExpertNetwork(expert).eval()
        self.network.load_state_dict(self.params['state_dict'])

    def predict(self, images, state, task):
        p = self.params
        with torch.inference_mode():
            q = (torch.from_numpy(state)-p['state_mean'])/p['state_scale']
            pred = self.network(torch.from_numpy(images)[None], q[None], torch.tensor([task]))[0]
            return (pred*p['target_scale']+p['target_mean']).numpy()


class RobotSensors:
    def __init__(self, robot, names):
        self.robot = robot
        model = robot.model
        self.names = names
        ids = model.actuator_trnid[:,0]
        self.actuator_names = [re.sub(r'^(robot0_|gripper0_(left|right)_)', '', model.joint(i).name) for i in ids]
        if len(self.names) != 43 or set(self.names) != set(self.actuator_names):
            raise ValueError('Dataset and simulator joint names do not match')
        self.joint_qpos = np.array([model.jnt_qposadr[ids[self.actuator_names.index(name)]] for name in self.names])
        finger_names = [self.names[i] for i in FINGERS]
        self.finger_order = {side:[finger_names.index(self.actuator_names[i]) for i in h['act']]
                             for side,h in robot.hands.items()}

    def image(self, width=640, height=480):
        sim = self.robot.env.base_env.sim
        return sim.render(width=width, height=height, camera_name=CAMERA)[::-1].copy()

    def joints(self):
        return self.robot.data.qpos[self.joint_qpos].astype(np.float32)

    def base_rotation(self):
        return Rotation.from_quat(self.robot.data.qpos[3:7], scalar_first=True)

    def heading(self):
        forward = self.base_rotation().apply([1.,0.,0.])
        return math.atan2(forward[1],forward[0])

    def wrist_poses(self):
        d = self.robot.data
        return {side: (d.site_xpos[h['site']].copy(), Rotation.from_quat(d.xquat[h['wrist']], scalar_first=True))
                for side,h in self.robot.hands.items()}

    def observation(self):
        d = self.robot.data
        return {'time_s': self.robot.tick/50, 'joint_names': self.names,
                'joint_angles_rad': self.joints().tolist(), 'base_orientation_wxyz': d.qpos[3:7].tolist(),
                'base_position_m': d.qpos[:3].tolist(), 'base_angular_velocity_rad_s': d.qvel[3:6].tolist()}


def wrap(angle):
    return math.remainder(angle, 2*math.pi)


class Rollout:
    def __init__(self, robot, checkpoints, task, output, max_seconds, lock_heading=False):
        self.robot = robot
        self.sensors = RobotSensors(robot, robot.env.robot_model.joint_names)
        self.policies = {name:LearnedExpert(checkpoints/f'{name}.pt',name) for name in ('move','action')}
        self.task = TASK_ORDER.index(task)
        self.output = output
        self.limit = round(max_seconds*50)
        self.video = cv2.VideoWriter(str(output/'episode.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 5., (1280,480))
        if not self.video.isOpened():
            raise ValueError('Cannot create recording')
        self.history = deque(maxlen=2)
        self.chunks, self.routes, self.success = [], [], []
        self.fingers = self.sensors.joints()[list(FINGERS)].astype(float)
        self.finger_commands = {side:self.fingers[order].copy() for side,order in self.sensors.finger_order.items()}
        self.nav = np.zeros(3)
        self.facing = self.sensors.heading()
        self.initial_facing = self.facing
        self.lock_heading = lock_heading
        self.height = -1.
        self.arm_hold = {}

    def move_command(self, prediction):
        heading = self.sensors.heading()
        if prediction is not None:
            self.nav = .65*self.nav+.35*np.clip(prediction[:3], [-.5,-.5,-1.2], [.5,.5,1.2])
            self.facing = (self.initial_facing if self.lock_heading else
                           wrap(heading+np.clip(wrap(self.facing-heading)+.1*self.nav[2], -.5, .5)))
            self.height = float(np.clip(prediction[3],.42,.85)) if prediction[3] < .70 else -1.
        else:
            self.nav[:] = 0.
        facing = wrap(round(self.facing/.10)*.10)
        speed = math.hypot(*self.nav[:2])
        if speed < .045 or self.height != -1.:
            return replace(PostureDecision.idle(), facing_yaw=facing, height=self.height)
        direction = wrap(round((heading+math.atan2(self.nav[1], self.nav[0]))/.18)*.18)
        speed = min(.55, max(.10, round(speed/.05)*.05))
        return replace(PostureDecision.idle(), mode='slow_walk', speed=speed,
                       movement_yaw=direction, facing_yaw=facing)

    def arm_command(self, prediction, anchors, root):
        if prediction is None:
            return self.carried_arms()
        self.fingers = prediction[12:].copy()
        output = {}
        for i,side in enumerate(('left','right')):
            pos, base_q = anchors[side]
            delta = prediction[i*6:i*6+3]
            target = pos+root.apply(delta)*min(1., .15/max(np.linalg.norm(delta),1e-9))
            relative_rotation = Rotation.from_rotvec(prediction[i*6+3:i*6+6])
            orientation = root*relative_rotation*root.inv()*base_q
            output[side] = target, orientation.as_quat(scalar_first=True), 0.
        return output

    def carried_arms(self):
        root = self.sensors.base_rotation()
        xyz = self.robot.data.qpos[:3]
        return {side:(xyz+root.apply(position), (root*orientation).as_quat(scalar_first=True), 0.)
                for side,(position,orientation) in self.arm_hold.items()}

    def remember_arms(self, values):
        root = self.sensors.base_rotation()
        xyz = self.robot.data.qpos[:3]
        self.arm_hold = {side:(root.inv().apply(position-xyz),
                              root.inv()*Rotation.from_quat(orientation,scalar_first=True))
                         for side,(position,orientation,_) in values.items()}

    def next_fingers(self):
        for side, order in self.sensors.finger_order.items():
            ids = self.robot.hands[side]['act']
            limits = self.robot.model.actuator_ctrlrange[ids]
            target = np.clip(self.fingers[order], limits[:,0], limits[:,1])
            old = self.finger_commands[side]
            old += np.clip(target-old, -.035, .035)
        return self.finger_commands

    def predict(self, choice):
        rgb = self.sensors.image(320,240)
        q = self.sensors.joints()
        image = image_tensor(rgb)
        t = self.robot.tick
        past = self.history[-1] if self.history and t-self.history[-1][0] == 10 else (t,image,q)
        self.history.append((t,image,q))
        images = np.concatenate((past[1], image))
        state = np.concatenate((q,q-past[2]))
        enabled = ('move','action') if choice == 'both' else (choice,)
        return {name:self.policies[name].predict(images,state,self.task) for name in enabled}

    def execute(self, expert, seconds):
        from humanoidmimicgen.dataset_playback import get_task_success

        ends = min(self.limit,self.robot.tick+round(seconds*50))
        while self.robot.tick < ends:
            predictions = self.predict(expert)
            anchors = self.sensors.wrist_poses()
            root = self.sensors.base_rotation()
            self.chunks.append({'time_s':self.robot.tick/50,'expert':expert,
                                'predictions':{k:v.tolist() for k,v in predictions.items()}})
            for k in range(CHUNK_USED):
                if self.robot.tick >= ends:
                    break
                nav = predictions['move'][k] if 'move' in predictions else None
                arms = predictions['action'][k] if 'action' in predictions else None
                motion = self.move_command(nav)
                goals = self.arm_command(arms,anchors,root)
                if arms is not None:
                    self.remember_arms(goals)
                for _ in range(min(TICKS_PER_STEP,ends-self.robot.tick)):
                    live = self.carried_arms() if arms is None else goals
                    self.robot.advance(hand_command(motion,live),finger_targets=self.next_fingers())
                    self.success.append(bool(get_task_success(self.robot.env)))
                    if self.robot.tick % 10 == 0:
                        frame = np.hstack((self.robot.capture(),self.sensors.image()))
                        cv2.putText(frame,f'Learned expert: {expert}',(16,25),cv2.FONT_HERSHEY_SIMPLEX,.62,(255,255,255),2)
                        self.video.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))

    def wait_for_choice(self):
        stem = self.output/f'route_{len(self.routes):02}'
        image, state = stem.with_suffix('.png'),stem.with_suffix('.json')
        cv2.imwrite(str(image),cv2.cvtColor(self.sensors.image(),cv2.COLOR_RGB2BGR))
        state.write_text(json.dumps(self.sensors.observation(),indent=2))
        print(json.dumps({'waiting_for_route':{'image':str(image),'self_state':str(state),
                          't':self.robot.tick/50,'choices':['move','action','both','stop']}}),flush=True)
        command = json.loads(input())
        expert = command.get('expert')
        seconds = float(command.get('seconds',0.))
        if (expert not in ('move','action','both','stop') or not math.isfinite(seconds)
                or (expert != 'stop' and not .2 <= seconds <= 8.)):
            raise ValueError('Use an expert and a 0.2–8 second execution window')
        self.routes.append({'time_s':self.robot.tick/50,'route':command,'image':image.name,'observation':state.name})
        (self.output/'routes.json').write_text(json.dumps(self.routes,indent=2,ensure_ascii=False))
        return expert,seconds

    def finish(self, task, error):
        self.video.release()
        final = self.robot.observe()
        success = [i+1 for i,val in enumerate(self.success) if val]
        result = {'task':task,'routing':'manual_camera_and_proprioception','api_calls':0,'error':error,
                  'lock_heading':self.lock_heading,
                  'any_success':bool(success),'final_success':bool(final['official_task_success']),
                  'success_frames':len(success),'first_success_s':success[0]/50 if success else None,
                  'simulation_seconds':self.robot.tick/50,'routes':self.routes,
                  'evaluation_only':{k:final[k] for k in ('objects','object_joints','hand_contacts','success_criteria')}}
        (self.output/'result.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
        (self.output/'expert_outputs.json').write_text(json.dumps(self.chunks))
        print(json.dumps(result,ensure_ascii=False),flush=True)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=TASKS,required=True)
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-seconds',type=float,default=24.)
    parser.add_argument('--lock-heading',action='store_true',help='Diagnostic: keep the initial robot heading target')
    args = parser.parse_args()
    if not 1. <= args.max_seconds <= 60.:
        parser.error('The simulation limit must be between 1 and 60 seconds')
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    select_software_egl()
    from .hmg_suite import HMGTaskSonic

    source = root.parent/f'humanoidmimicgen/external/source_demo/datasets/{args.task}/demo.hdf5'
    robot = HMGTaskSonic(args.task,root.parent/'SONIC',source)
    try:
        rollout = Rollout(robot,args.checkpoints,args.task,args.output,args.max_seconds,args.lock_heading)
        error = None
        try:
            while robot.tick < rollout.limit:
                expert,seconds = rollout.wait_for_choice()
                if expert == 'stop':
                    break
                rollout.execute(expert,seconds)
        except (EOFError, ValueError, RuntimeError) as exc:
            error = {'type':type(exc).__name__, 'message':str(exc)}
        finally:
            rollout.finish(args.task,error)
    finally:
        robot.close()


if __name__ == '__main__':
    main()
