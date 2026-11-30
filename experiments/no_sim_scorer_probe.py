"""One frozen-policy flow-residual query to choose among candidate actions."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from impulse_probe import Experiment, ROOT
from flow_reuse_boundary import sampler


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--level',required=True)
    ap.add_argument('--seeds',nargs='+',type=int,required=True)
    ap.add_argument('--indices',nargs='+',type=int,required=True)
    ap.add_argument('--steps',type=int,default=64)
    ap.add_argument('--prefix',type=int,default=0)
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    assert args.level in ('hard_lunar_lander','grasp_easy','catcher_v3','catapult')
    assert args.steps >= 8 and (args.steps-8)%4 == 0
    assert 0 <= args.prefix <= 2
    exp=Experiment(args.level);sample=sampler(exp)
    dims=jnp.asarray(exp.action_dims)
    @jax.jit
    def consistency(key,ob,final):
        z=jax.random.normal(key,(8,8,6))
        x=(final+z)/2
        v=exp.policy(jnp.repeat(ob[None],8,axis=0),x,jnp.asarray(.5,dtype=jnp.float32))
        residual=jnp.take(v-(final-z),dims,axis=-1)
        return jnp.mean(jnp.square(residual),axis=(1,2))
    out=ROOT/args.output;out.parent.mkdir(parents=True,exist_ok=True)
    result={'args':vars(args),'active_action_dims':exp.action_dims,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'protocol':'experiments/results/20261201/NO_SIM_SCORER_PROTOCOL.md','cases':[]}
    for seed in args.seeds:
        for index,obs,state,_,key,old_final,_ in exp.new_states(seed,args.indices):
            changed=exp.impulse(state,-4.);new_obs=exp.env.get_obs(changed)
            names=['single_cold','cold_consistency','refresh_consistency','rewind_consistency']
            actions=[];scores={};chosen={}
            pools={kind:np.asarray(sample(key,obs,new_obs,3,kind)[0]).copy() for kind in ['cold','refresh','rewind']}
            if args.prefix:
                fixed=np.asarray(old_final[0,:args.prefix])
                for pool in pools.values():
                    pool[:,:args.prefix]=fixed[None]
            actions.append(pools['cold'][0]);chosen['single_cold']=0
            for kind in ['cold','refresh','rewind']:
                values=np.asarray(consistency(key,new_obs,jnp.asarray(pools[kind])))
                assert np.all(np.isfinite(values))
                pick=int(values.argmin())
                namescore=kind+'_consistency'
                actions.append(pools[kind][pick]);chosen[namescore]=pick;scores[namescore]=values.tolist()
            outcome=exp.evaluate(changed,np.stack(actions),seed+index*997,2,args.steps)
            case={'trajectory_seed':seed,'state_index':index,'dvx':-4.,'t':.6,'d':args.prefix,
                  'results':{name:np.asarray(outcome['success'])[:,i].tolist() for i,name in enumerate(names)},
                  'selected_indices':chosen,'scores':scores}
            result['cases'].append(case);out.write_text(json.dumps(result,indent=2))
            print(args.level,seed,index,case['results'],flush=True)
    print('Saved',out,flush=True)


if __name__=='__main__':main()
