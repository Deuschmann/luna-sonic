"""Locked-budget flow-state reuse versus restart boundary scan, Kinetix."""
import argparse
import functools
import hashlib
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from impulse_probe import Experiment, ROOT


def sampler(exp):
    @functools.partial(jax.jit, static_argnames=('k','kind'))
    def sample(key,old_obs,new_obs,k,kind):
        z=jax.random.normal(key,(8,8,6))
        old=jnp.repeat(old_obs[None],8,axis=0)
        new=jnp.repeat(new_obs[None],8,axis=0)
        x=z
        for j in range(k):x=x+.2*exp.policy(old,x,jnp.asarray(j*.2,dtype=jnp.float32))
        m=5-k
        if kind=='cold':x=z;t=0.
        elif kind=='refresh':t=k*.2
        else:
            x=(k-1)/k*x+z/k;t=(k-1)*.2
        dt=(1-t)/m
        first=None
        for j in range(m):
            tau=jnp.asarray(t+j*dt,dtype=jnp.float32)
            v=exp.policy(new,x,tau)
            if j==0:first=x+(1-tau)*v
            x=x+dt*v
        return x,first
    return sample


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',nargs='+',type=int,required=True)
    ap.add_argument('--level',default='hard_lunar_lander')
    ap.add_argument('--indices',nargs='+',type=int,default=[0,4,8,12])
    ap.add_argument('--impulses',nargs='+',type=float)
    ap.add_argument('--t-indices',nargs='+',type=int)
    ap.add_argument('--steps',type=int,default=64)
    ap.add_argument('--mode',choices=['tight','prefix'],required=True)
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    assert args.steps >= 8 and (args.steps-8)%4 == 0
    out=ROOT/args.output;out.parent.mkdir(parents=True,exist_ok=True)
    exp=Experiment(args.level);sample=sampler(exp)
    def effective_command(actions):
        motors=np.clip(actions[...,list(exp.active_motor_dims)],-1,1)
        thrusters=np.clip(actions[...,list(exp.active_thruster_dims)],0,1)
        return np.concatenate((motors,thrusters),axis=-1)
    @functools.partial(jax.jit,static_argnames=('d',))
    def rtc_action(key,ob,old,d):
        return exp.policy.realtime_action(key,ob[None],5,old[None],d,4,'exp',5.0)[0]
    result={'args':vars(args),'active_action_dims':exp.action_dims,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'protocol':'experiments/results/20261201/FLOW_REUSE_BOUNDARY_PROTOCOL.md',
            'cases':[]}
    for seed in args.seeds:
        for index,obs,state,previous,key,old_final,_ in exp.new_states(seed,args.indices):
            for dvx in (args.impulses if args.impulses is not None else ([-.5,.5,-2.,2.,-4.,4.] if args.mode=='tight' else [-2.,2.,-4.,4.])):
                changed=exp.impulse(state,dvx);new_obs=exp.env.get_obs(changed)
                for k in (args.t_indices if args.t_indices is not None else ([3,4] if args.mode=='tight' else [3])):
                    for d in ([0] if args.mode=='tight' else [1,2]):
                        fixed=np.asarray(old_final[0,:d])
                        names=['cold','refresh','rewind']
                        actions=[];score_details={};boundaries={}
                        for kind in names:
                            final,first=sample(key,obs,new_obs,k,kind)
                            final=np.array(final)
                            if d:
                                final[:,:d]=fixed[None]
                            scores=exp.score(exp.start(changed,final))
                            chosen=int(scores.argmin())
                            actions.append(final[chosen])
                            score_details[kind]={'selected':chosen,'scores':scores.tolist()}
                            if d:
                                v=effective_command(final[chosen])
                                boundaries[kind]=float(np.linalg.norm(v[d]-v[d-1]))
                        if d:
                            # Upstream guided RTC, single branch, then the same hard
                            # committed prefix used by the other methods.
                            rtc=np.array(rtc_action(key,new_obs,jnp.asarray(old_final[0]),d))
                            rtc[:d]=fixed
                            actions.append(rtc);names.append('rtc')
                            v=effective_command(rtc)
                            boundaries['rtc']=float(np.linalg.norm(v[d]-v[d-1]))
                        outcome=exp.evaluate(changed,np.stack(actions),seed+index*997,2,args.steps)
                        c={'trajectory_seed':seed,'state_index':index,'dvx':dvx,'t':k*.2,'d':d,
                           'results':{name:{'success':np.asarray(outcome['success'])[:,i].tolist(),
                                            'boundary_jump':boundaries.get(name)}
                                      for i,name in enumerate(names)},
                           'selection':score_details}
                        result['cases'].append(c)
                        out.write_text(json.dumps(result,indent=2,allow_nan=False))
                        print(args.mode,seed,index,dvx,k,d,{name:c['results'][name]['success'] for name in names},flush=True)
    print('Saved',out,flush=True)


if __name__=='__main__':main()
