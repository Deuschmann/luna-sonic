"""Equal one-new-velocity-call selection diagnostic; reuse held-out outcomes.

Added after observing candidate-refresh gains. Exploratory mechanism analysis,
not a separately held-out confirmation of an optimized pruning algorithm.
"""
import json
from pathlib import Path
import hashlib
import numpy as np
from impulse_probe import Experiment,ROOT


def main():
    source=ROOT/"probe_output/impulse_validation/results.json"
    data=json.loads(source.read_text());exp=Experiment();rows=[]
    out=ROOT/"probe_output/first_feedback.json"
    for seed in data["args"]["trajectory_seeds"]:
        for index,obs,state,previous,key,old,est in exp.new_states(seed,data["args"]["indices"]):
            for case in [c for c in data["cases"] if c["trajectory_seed"]==seed and c["state_index"]==index]:
                changed=exp.impulse(state,case["dvx"]);new_obs=exp.env.get_obs(changed)
                candidates={"fresh3":exp.fresh_three(key,new_obs),"fresh":exp.trace(key,new_obs,new_obs,0)}
                result={"trajectory_seed":seed,"state_index":index,"dvx":case["dvx"],"methods":{}}
                for pool,(final,estimates) in candidates.items():
                    np.testing.assert_allclose(exp.score(exp.start(changed,final)),case["pools"][pool]["short_score"],atol=2e-4,rtol=2e-4)
                    score=exp.score(exp.start(changed,estimates[0]));chosen=int(score.argmin())
                    success=np.mean(case["pools"][pool]["success"],axis=0)
                    result["methods"][pool+"_one_new_call"]={"chosen":chosen,"success":float(success[chosen]),"scores":score.tolist()}
                result["methods"]["refresh_one_new_call"]={"chosen":case["selections"]["refresh_early3_dynamics"]["index"],
                    "success":case["summary"]["methods"]["refresh_early3_dynamics"]}
                rows.append(result)
                out.write_text(json.dumps({"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
                    "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "scope":"Exploratory equal-new-velocity-call selection; exact 8-step physics scoring; no outcome labels used by selectors.","cases":rows},indent=2))
                print(seed,index,case["dvx"],{k:v['success'] for k,v in result['methods'].items()},flush=True)


if __name__=="__main__":main()
