"""Continuous G1 walk-to-table and physical grasp experiment.

SONIC controls locomotion/balance; a scripted task state machine supplies arm
IK references and finger targets. There is no object attachment constraint.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .g1_sonic import SonicPolicy, rotation
from .render import png_bytes


def smooth(u):
    u = np.clip(u, 0., 1.)
    return u * u * (3 - 2 * u)


def scene_xml(sonic, object_position):
    folder = sonic / 'gear_sonic/data/robot_model/model_data/g1'
    root = ET.parse(folder / 'g1_29dof_with_hand.xml').getroot()
    root.find('compiler').set('meshdir', str((folder / 'meshes').resolve()))
    scene = ET.parse(folder / 'scene_43dof.xml').getroot()
    for child in scene:
        if child.tag in ('include', 'default'): continue
        original = root.find(child.tag)
        if original is None: root.append(child)
        else:
            for item in child: original.append(item)
    world = root.find('worldbody')
    for site in list(world.findall('site')): world.remove(site)
    wrist = root.find(".//body[@name='left_wrist_yaw_link']")
    ET.SubElement(wrist, 'site', name='left_grasp', pos='0.14 -0.04 0', size='.004', rgba='0 0 0 0')
    # Original contact meshes are retained; friction is increased for the object.
    x, y, z = object_position
    table_z = z - .025
    ET.SubElement(world, 'geom', name='table', type='box', pos=f'{x+.34} {y} {table_z-.025}',
                  size='.40 .40 .025', rgba='.45 .30 .17 1', friction='1 .005 .0001')
    for dx in (-.33, .33):
        for dy in (-.33, .33):
            ET.SubElement(world, 'geom', name=f'table_leg_{dx}_{dy}', type='box',
                          pos=f'{x+.34+dx} {y+dy} {(table_z-.05)/2}',
                          size=f'.025 .025 {(table_z-.05)/2}', rgba='.16 .18 .21 1')
    obj = ET.SubElement(world, 'body', name='target_object', pos=' '.join(map(str, object_position)))
    ET.SubElement(obj, 'freejoint', name='target_free')
    ET.SubElement(obj, 'geom', name='target_geom', type='box', size='.025 .035 .025', mass='.06',
                  rgba='1 .35 .05 1', friction='1.5 .01 .001', condim='4', solref='.008 1')
    if root.find('visual/global') is None:
        root.find('visual').append(ET.Element('global', offwidth='960', offheight='720'))
    return ET.tostring(root, encoding='unicode')


class WalkGrasp:
    def __init__(self, sonic, object_position, close_fingers=True):
        self.policy = SonicPolicy(sonic, 'walking_quip_360_R_002__A428')
        self.xml = scene_xml(sonic, object_position)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.model.opt.timestep = .002
        self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.model.opt.iterations = 80
        self.data = mujoco.MjData(self.model)
        self.ik = mujoco.MjData(self.model)
        m, d, p = self.model, self.data, self.policy
        self.act = np.array([i for i in range(m.nu) if 'hand' not in m.actuator(i).name])
        self.joints = m.actuator_trnid[self.act, 0]
        self.qa, self.va = m.jnt_qposadr[self.joints], m.jnt_dofadr[self.joints]
        self.hands = np.array([i for i in range(m.nu) if 'hand' in m.actuator(i).name])
        self.hj = m.actuator_trnid[self.hands, 0]
        self.hqa, self.hva = m.jnt_qposadr[self.hj], m.jnt_dofadr[self.hj]
        self.left = np.array([i for i,a in enumerate(self.hands) if m.actuator(a).name.startswith('left')])
        self.arm = np.arange(15,22)
        self.site = m.site('left_grasp').id
        self.object_body = m.body('target_object').id
        self.object_geom = m.geom('target_geom').id
        # Rotate the whole reference trajectory by +90 degrees: approach along +X.
        turn = np.array([np.sqrt(.5), 0., 0., np.sqrt(.5)])
        self.turn = rotation(turn)
        for i in range(len(p.quaternions)):
            q = np.zeros(4)
            mujoco.mju_mulQuat(q,turn,p.quaternions[i])
            p.quaternions[i] = q / np.linalg.norm(q)
        p.positions = p.positions @ self.turn.T
        d.qpos[:3], d.qpos[3:7] = p.positions[0], p.quaternions[0]
        d.qpos[self.qa] = p.joints[0,p.parameters['isaaclab_to_mujoco']]
        d.qvel[:3] = self.turn @ p.linear_velocities[0]
        d.qvel[3:6] = rotation(d.qpos[3:7]).T @ self.turn @ p.angular_velocities[0]
        d.qvel[self.va] = p.velocities[0,p.parameters['isaaclab_to_mujoco']]
        mujoco.mj_forward(m,d)
        self.object_start = d.xpos[self.object_body].copy()
        self.initial_xy = d.qpos[:2].copy()
        self.arm_target = d.qpos[self.qa[self.arm]].copy()
        self.stand = p.joints[-1].copy()
        self.hold_quat = p.quaternions[-1].copy()
        # Palm down: local X forward, local Y up, local Z to robot's right.
        self.hand_rotation = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
        self.hover_start = None
        self.closed_target = np.array([.0, .8, 1.2, -1.0, -1.2, -1.0, -1.2])
        self.close_fingers = close_fingers

    def solve_arm(self, target, orient_weight=0.25):
        m,d,w = self.model,self.data,self.ik
        w.qpos[:] = d.qpos
        w.qpos[self.qa[self.arm]] = self.arm_target
        jacp,jacr = np.zeros((3,m.nv)),np.zeros((3,m.nv))
        for _ in range(35):
            mujoco.mj_forward(m,w)
            rot = w.site_xmat[self.site].reshape(3,3)
            ep = target - w.site_xpos[self.site]
            er = sum(np.cross(rot[:,i], self.hand_rotation[:,i]) for i in range(3))*.5
            if np.linalg.norm(ep)<.0003 and np.linalg.norm(er)<.003: break
            mujoco.mj_jacSite(m,w,jacp,jacr,self.site)
            j = np.vstack([jacp[:,self.va[self.arm]],orient_weight*jacr[:,self.va[self.arm]]])
            e = np.r_[ep,orient_weight*er]
            dq = j.T @ np.linalg.solve(j@j.T+.00015*np.eye(6),e)
            dq *= min(1.,.08/max(np.abs(dq).max(),1e-8))
            w.qpos[self.qa[self.arm]] = np.clip(w.qpos[self.qa[self.arm]]+dq,
                m.jnt_range[self.joints[self.arm],0]+.02,m.jnt_range[self.joints[self.arm],1]-.02)
        self.arm_target = w.qpos[self.qa[self.arm]].copy()
        return float(np.linalg.norm(ep))

    def contacts(self):
        names=[]
        for c in self.data.contact[:self.data.ncon]:
            if self.object_geom in (c.geom1,c.geom2) and c.dist<=0:
                other = c.geom2 if c.geom1 == self.object_geom else c.geom1
                names.append(self.model.body(self.model.geom_bodyid[other]).name)
        return sorted(set(names))

    def step(self,tick):
        p,m,d=self.policy,self.model,self.data
        t=tick*.02
        walk_end=len(p.joints)*.02
        ik_error=0.
        if t<walk_end:
            phase='walk'
            ref=None
        else:
            tau=t-walk_end
            phase='settle' if tau<2 else 'reach' if tau<5 else 'descend' if tau<7 else 'close' if tau<8.5 else 'lift' if tau<10.5 else 'hold'
            ref_q=np.tile(self.stand,(10,1));ref_v=np.zeros((10,29))
            if tau>=2:
                if self.hover_start is None:
                    self.hover_start=d.site_xpos[self.site].copy()
                    self.initial_hand_rotation=d.site_xmat[self.site].reshape(3,3).copy()
                    self.arm_target=d.qpos[self.qa[self.arm]].copy()
                obj=self.object_start
                hover=obj+np.array([0.,0.,.12])
                if tau<5:
                    middle=np.array([self.hover_start[0],obj[1],hover[2]])
                    if tau<3.5:
                        target=self.hover_start+(middle-self.hover_start)*smooth((tau-2)/1.5)
                    else:
                        target=middle+(hover-middle)*smooth((tau-3.5)/1.5)
                    blend=smooth((tau-2)/2.)
                    goal_rotation=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
                    u,_,v=np.linalg.svd((1-blend)*self.initial_hand_rotation+blend*goal_rotation)
                    self.hand_rotation=u@v
                elif tau<7:
                    target=hover+(obj-hover)*smooth((tau-5)/2)
                elif tau<8.5:
                    target=obj
                else:
                    target=obj+np.array([0.,0.,.18*smooth((tau-8.5)/2)])
                ik_error=self.solve_arm(target)
                ref_q[:,p.parameters['isaaclab_to_mujoco'][self.arm]]=self.arm_target
            ref=(ref_q,ref_v,np.tile(self.hold_quat,(10,1)))
        target=p.infer(d.qpos[self.qa],d.qvel[self.va],d.qpos[3:7],d.qvel[3:6],min(tick,len(p.joints)-1),reference=ref)
        kp,kd=p.parameters['kps'].copy(),p.parameters['kds'].copy()
        hand_target=np.zeros(len(self.hands))
        if t>=walk_end+2:
            # Task-space arm servo; SONIC still receives arm reference for balance.
            target[self.arm]=self.arm_target
            kp[self.arm]=[60,60,40,50,15,12,12]
            kd[self.arm]=[4,4,3,3,1,1,1]
            if t>=walk_end+7 and self.close_fingers:
                hand_target[self.left]=self.closed_target*smooth((t-walk_end-7)/1.0)
        for _ in range(10):
            torque=kp*(target-d.qpos[self.qa])-kd*d.qvel[self.va]
            if t>=walk_end+2:
                torque[self.arm]+=d.qfrc_bias[self.va[self.arm]]
            d.ctrl[self.act]=torque
            d.ctrl[self.hands]=5.*(hand_target-d.qpos[self.hqa])-.15*d.qvel[self.hva]
            mujoco.mj_step(m,d)
        mujoco.mj_forward(m,d)
        return dict(time=float(d.time),phase=phase,base=d.qpos[:3].tolist(),
                    object=d.xpos[self.object_body].tolist(),hand=d.site_xpos[self.site].tolist(),
                    lift=float(d.xpos[self.object_body,2]-self.object_start[2]),contacts=self.contacts(),ik_error=ik_error)


def render_run(folder):
    m=mujoco.MjModel.from_xml_path(str((folder/'scene.xml').resolve()))
    m.vis.global_.offwidth=960;m.vis.global_.offheight=720
    d=mujoco.MjData(m)
    trajectory=np.load(folder/'trajectory.npz')
    camera=mujoco.MjvCamera()
    camera.azimuth=105;camera.elevation=-16;camera.distance=3.0
    r=mujoco.Renderer(m,height=480,width=640)
    detail=mujoco.Renderer(m,height=180,width=240)
    close_camera=mujoco.MjvCamera()
    close_camera.azimuth=100;close_camera.elevation=-25;close_camera.distance=.45
    object_id=m.body('target_object').id
    video=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
                            '-s','640x480','-r','12.5','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p',
                            '-movflags','+faststart',str(folder/'walk_grasp.mp4')],stdin=subprocess.PIPE)
    try:
        for i in range(0,len(trajectory['qpos']),4):
            d.qpos[:]=trajectory['qpos'][i]
            mujoco.mj_forward(m,d)
            camera.distance=3.0-.6*smooth((i/50-9.)/2.)
            camera.lookat[:]=[d.qpos[0]+.25,d.qpos[1],.8]
            r.update_scene(d,camera=camera)
            rgb=r.render()
            if i>=650:
                close_camera.lookat[:]=d.xpos[object_id]
                detail.update_scene(d,camera=close_camera)
                rgb[8:192,8:252]=np.array([240,240,240],dtype=np.uint8)
                rgb[10:190,10:250]=detail.render()
            video.stdin.write(rgb.tobytes())
            if i%100==0:(folder/f'frame_{i:04d}.png').write_bytes(png_bytes(rgb))
            if i%100==0:print(f'Rendered {i/50:.1f}s / {len(trajectory["qpos"])/50:.1f}s',flush=True)
        (folder/'final.png').write_bytes(png_bytes(rgb))
    finally:
        r.close();detail.close();video.stdin.close()
        if video.wait()!=0:raise RuntimeError('ffmpeg failed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--sonic-root',type=Path,default=Path(__file__).resolve().parents[3]/'SONIC')
    parser.add_argument('--seconds',type=float,default=22.)
    parser.add_argument('--object',type=float,nargs=3,default=[5.40,.10,.80])
    parser.add_argument('--render-only',action='store_true')
    parser.add_argument('--no-close-fingers',action='store_true',help='Negative control: execute the same path with fingers open')
    args=parser.parse_args()
    if args.render_only:
        render_run(args.output);return
    if not np.isfinite(args.seconds) or not 0<args.seconds<=120:
        parser.error('--seconds must be in (0, 120]')
    if not np.isfinite(args.object).all():
        parser.error('--object coordinates must be finite')
    args.output.mkdir(parents=True,exist_ok=False)
    sim=WalkGrasp(args.sonic_root,args.object,close_fingers=not args.no_close_fingers)
    (args.output/'scene.xml').write_text(sim.xml)
    states=[];logs=[];actions=[];last_phase=None
    start=time.monotonic()
    for tick in range(round(args.seconds*50)):
        obs=sim.step(tick)
        logs.append(obs);states.append(sim.data.qpos.copy());actions.append(sim.policy.last_action.copy())
        if obs['phase']!=last_phase or tick%100==0:
            print(json.dumps(obs),flush=True);last_phase=obs['phase']
        if not np.isfinite(sim.data.qpos).all() or sim.data.qpos[2]<.35:
            print('Stopped: robot fell or non-finite state',flush=True);break
    hold=[o for o in logs if o['phase']=='hold']
    held=[o['lift']>.10 and any('left_hand_thumb' in c for c in o['contacts'])
          and any('left_hand_index' in c or 'left_hand_middle' in c for c in o['contacts'])
          and 'world' not in o['contacts'] for o in hold]
    completed = len(states) == round(args.seconds*50)
    upright = np.isfinite(states).all() and np.min(np.array(states)[:,2])>=.35
    result=dict(success=bool(completed and upright and len(held)>=50 and np.mean(held)>=.95),
                held_fraction=float(np.mean(held)) if held else 0.,
                final=logs[-1],seconds=logs[-1]['time'],wall_seconds=time.monotonic()-start,
                controller='SONIC locomotion/balance + arm IK/PD + native finger PD',
                object_attachment=False,continuous_physics=True,
                close_fingers=sim.close_fingers,hold_duration_s=len(hold)*.02,
                base_displacement=float(np.linalg.norm(sim.data.qpos[:2]-sim.initial_xy)),
                pelvis_min=float(np.min(np.array(states)[:,2])))
    np.savez_compressed(args.output/'trajectory.npz',qpos=states,actions=actions)
    (args.output/'observations.json').write_text(json.dumps(logs))
    (args.output/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    return 0 if result['success'] else 2


if __name__=='__main__':raise SystemExit(main())
