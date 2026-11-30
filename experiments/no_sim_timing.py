"""GPU expert-plus-flow-score cost in the targeted two-call budget."""
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from model import FlowPolicy,ModelConfig
jax.config.update('jax_default_matmul_precision','highest')


def measure(fn,*args):
    for _ in range(5):jax.block_until_ready(fn(*args))
    samples=[]
    for _ in range(50):
        start=time.perf_counter();jax.block_until_ready(fn(*args))
        samples.append(1000*(time.perf_counter()-start))
    return {'median_ms':float(np.median(samples)),'p95_ms':float(np.percentile(samples,95)),'samples_ms':samples}


def main():
    assert jax.default_backend()=='gpu'
    old=jnp.asarray(np.load(ROOT/'probe_output/cpu_initial/hard_lunar_lander_samples.npz')['obs'][0])
    new=old.at[0].add(.01)  # cost-only synthetic feature change
    policy=FlowPolicy(obs_dim=old.size,action_dim=6,config=ModelConfig(),rngs=nnx.Rngs(0))
    with (ROOT/'assets/bc/31/policies/worlds_l_hard_lunar_lander.pkl').open('rb') as f:
        graph,weights=nnx.split(policy);weights.replace_by_pure_dict(pickle.load(f));policy=nnx.merge(graph,weights)
    key=jax.random.key(20261201)
    @jax.jit
    def old_prefix(key,ob):
        z=jax.random.normal(key,(8,8,6));x=z;ob=jnp.repeat(ob[None],8,axis=0)
        for j in range(3):x=x+.2*policy(ob,x,jnp.asarray(j*.2,dtype=jnp.float32))
        return x
    @jax.jit
    def single_cold(key,ob):return policy.action(key,ob[None],2)
    def batch(kind):
        @jax.jit
        def run(key,ob,x_old):
            z=jax.random.normal(key,(8,8,6));obs=jnp.repeat(ob[None],8,axis=0)
            if kind=='cold':x=z;t=0.
            elif kind=='refresh':x=x_old;t=.6
            else:x=(2*x_old+z)/3;t=.4
            dt=(1-t)/2
            for j in range(2):x=x+dt*policy(obs,x,jnp.asarray(t+j*dt,dtype=jnp.float32))
            residual=policy(obs,(x+z)/2,jnp.asarray(.5,dtype=jnp.float32))-(x-z)
            score=jnp.mean(jnp.square(residual[...,jnp.array([0,4,5])]),axis=(1,2))
            return x[jnp.argmin(score)]
        return run
    x_old=old_prefix(key,old)
    results={'sunk_old_prefix3_N8':measure(old_prefix,key,old),
             'single_cold2_N1':measure(single_cold,key,new)}
    for kind in ['cold','refresh','rewind']:
        results[kind+'2_N8_plus_flow_score']=measure(batch(kind),key,new,x_old)
    data={'device':[d.device_kind for d in jax.devices()],'jax':jax.__version__,
          'active_action_dims':[0,4,5],
          'precision':'highest/FP32','timing':results,
          'scope':'Expert plus one new-observation flow-consistency query and selection; old N8 prefix separately reported. Precomputed symbolic features, no visual encoder, environment, transport or full robot end-to-end latency.',
          'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    out=ROOT/'probe_output/action_dim_no_sim_timing.json';out.write_text(json.dumps(data,indent=2))
    print(json.dumps({k:v['median_ms'] for k,v in results.items()},indent=2))


if __name__=='__main__':main()
