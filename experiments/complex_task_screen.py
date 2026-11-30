"""Screen official frozen contact-task policies before transplanting an impulse test."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from impulse_probe import Experiment,ROOT


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--level',required=True)
    ap.add_argument('--seeds',nargs='+',type=int,default=[20261210,20261211,20261212])
    ap.add_argument('--indices',nargs='+',type=int,default=[4,8,12])
    ap.add_argument('--steps',type=int,default=128)
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    exp=Experiment(args.level)
    out=ROOT/args.output;out.parent.mkdir(parents=True,exist_ok=True)
    result={'args':vars(args),'checkpoint_sha256':hashlib.sha256(exp.checkpoint.read_bytes()).hexdigest(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':[]}
    for seed in args.seeds:
        for index,obs,state,_,_,final,_ in exp.new_states(seed,args.indices):
            x=exp.evaluate(state,np.asarray(final[:1]),seed+index*997,2,args.steps)
            c={'seed':seed,'index':index,'success':np.asarray(x['success'])[:,0].tolist(),
               'ended':np.asarray(x['ended'])[:,0].tolist(),
               'steps_to_terminal_or_horizon':np.asarray(x['steps_to_terminal_or_horizon'])[:,0].tolist()}
            result['cases'].append(c);out.write_text(json.dumps(result,indent=2))
            print(args.level,seed,index,c,flush=True)
    print('Saved',out,flush=True)


if __name__=='__main__':main()
