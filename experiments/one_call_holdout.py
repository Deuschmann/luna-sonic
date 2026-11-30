"""Exact replay of the original one-new-velocity-call early-pruning selectors."""
import json
import hashlib
from pathlib import Path
import numpy as np
from impulse_probe import Experiment,ROOT


def main():
    source=ROOT/'experiments/results/20261201/geometry_holdout_outcomes.json'
    data=json.loads(source.read_text())
    lookup={(c['trajectory_seed'],c['state_index'],c['dvx']):c for c in data['cases']}
    exp=Experiment();rows=[]
    out=ROOT/'probe_output/one_call_holdout.json'
    for seed in data['args']['trajectory_seeds']:
        for index,obs,state,_,key,_,_ in exp.new_states(seed,data['args']['indices']):
            for dvx in data['args']['impulses']:
                case=lookup[(seed,index,dvx)]
                changed=exp.impulse(state,dvx);new_obs=exp.env.get_obs(changed)
                row={'trajectory_seed':seed,'state_index':index,'dvx':dvx,'methods':{}}
                for pool,func in [('fresh3',lambda:exp.fresh_three(key,new_obs)),
                                  ('fresh',lambda:exp.trace(key,new_obs,new_obs,0))]:
                    final,estimates=func();final=np.asarray(final);estimates=np.asarray(estimates)
                    score=exp.score(exp.start(changed,estimates[0]));chosen=int(score.argmin())
                    if pool in case['pools']:
                        np.testing.assert_allclose(exp.score(exp.start(changed,final)),case['pools'][pool]['short_score'],atol=2e-4,rtol=2e-4)
                        success=np.asarray(case['pools'][pool]['success'])[:,chosen].tolist()
                    else:
                        # Branches are independent after the one-call choice. Evaluate
                        # just the selected final action, with the same common noises.
                        outcome=exp.evaluate(changed,final[chosen:chosen+1],seed+index*997,2,64)
                        success=np.asarray(outcome['success'])[:,0].tolist()
                    row['methods'][pool+'_one_new_call']={'chosen':chosen,'success':success,'short_score_at_choice':score.tolist()}
                refresh_index=case['selections']['refresh_early3_dynamics']['index']
                row['methods']['refresh_one_new_call']={'chosen':refresh_index,
                    'success':np.asarray(case['pools']['refresh']['success'])[:,refresh_index].tolist(),
                    'short_score_at_choice':case['scores']['refresh_early_dynamics']}
                rows.append(row)
                out.write_text(json.dumps({'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                   'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   'scope':'Exact original one-call selectors. N=8 early physics scores; complete only selected branch after choice. Matching noise and 64-step follow-up.',
                   'cases':rows},indent=2))
                print(seed,index,dvx,{k:v['success'] for k,v in row['methods'].items()},flush=True)
    print('Saved',out,flush=True)


if __name__=='__main__':main()
