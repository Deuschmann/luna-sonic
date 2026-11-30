"""Post-feedback GPU action-expert timing, excluding feature encoding and scoring."""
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
sys.path.insert(0,str(ROOT/"src"))
from model import FlowPolicy,ModelConfig
jax.config.update("jax_default_matmul_precision","highest")


def measure(fn,*args):
    for _ in range(5):jax.block_until_ready(fn(*args))
    times=[]
    for _ in range(50):
        start=time.perf_counter();jax.block_until_ready(fn(*args));times.append(1000*(time.perf_counter()-start))
    return {"median_ms":float(np.median(times)),"p95_ms":float(np.percentile(times,95)),"samples_ms":times}


def main():
    assert jax.default_backend()=="gpu"
    obs=jnp.asarray(np.load(ROOT/"probe_output/cpu_initial/hard_lunar_lander_samples.npz")["obs"][0])
    # Timing only: a precomputed feature vector, not a new visual-encoder call.
    new_obs=obs.at[0].add(.01)
    policy=FlowPolicy(obs_dim=obs.size,action_dim=6,config=ModelConfig(),rngs=nnx.Rngs(0))
    with (ROOT/"assets/bc/31/policies/worlds_l_hard_lunar_lander.pkl").open("rb") as f:
        graph,weights=nnx.split(policy);weights.replace_by_pure_dict(pickle.load(f));policy=nnx.merge(graph,weights)
    @jax.jit
    def prefix(key,ob):
        noise=jax.random.normal(key,(8,8,6));observations=jnp.repeat(ob[None],8,axis=0)
        def body(carry,_):
            x,t=carry
            return (x+.2*policy(observations,x,t),t+.2),None
        return jax.lax.scan(body,(noise,0.),None,length=2)[0][0]
    @jax.jit
    def finish(x,ob):
        observations=jnp.repeat(ob[None],8,axis=0)
        def body(carry,_):
            x,t=carry
            return (x+.2*policy(observations,x,t),t+.2),None
        return jax.lax.scan(body,(x,.4),None,length=3)[0][0]
    fresh3=jax.jit(lambda key,ob:policy.action(key,jnp.repeat(ob[None],8,axis=0),3))
    fresh5=jax.jit(lambda key,ob:policy.action(key,jnp.repeat(ob[None],8,axis=0),5))
    single3=jax.jit(lambda key,ob:policy.action(key,ob[None],3))
    @jax.jit
    def refresh_pruned(x,ob,scores):
        # Scores are precomputed: this isolates expert compute and excludes the
        # simulator/world-model scorer and host/device synchronization it needs.
        v=policy(jnp.repeat(ob[None],8,axis=0),x,jnp.asarray(.4,dtype=jnp.float32))
        estimate=x+.6*v
        chosen=jnp.argmin(scores)
        x=jax.lax.dynamic_slice_in_dim(x+.2*v,chosen,1)
        def body(carry,_):
            x,t=carry
            return (x+.2*policy(ob[None],x,t),t+.2),None
        final=jax.lax.scan(body,(x,.6),None,length=2)[0][0]
        return final,estimate
    key=jax.random.key(20261201);x=prefix(key,obs)
    np.testing.assert_allclose(np.asarray(finish(x,obs)),np.asarray(fresh5(key,obs)),atol=2e-4,rtol=2e-4)
    scores=jnp.arange(8,dtype=jnp.float32)
    np.testing.assert_allclose(np.asarray(refresh_pruned(x,new_obs,scores)[0][0]),
                               np.asarray(finish(x,new_obs)[0]),atol=2e-4,rtol=2e-4)
    timings={"sunk_prefix2_N8":measure(prefix,key,obs),
             "refresh_remaining3_N8":measure(finish,x,new_obs),
             "restart3_N8":measure(fresh3,key,new_obs),
             "restart5_N8":measure(fresh5,key,new_obs),
             "restart3_N1":measure(single3,key,new_obs),
             "refresh_one_new_call_keep1_scorer_excluded":measure(refresh_pruned,x,new_obs,scores)}
    result={"devices":[d.device_kind for d in jax.devices()],"jax":jax.__version__,"precision":"highest/FP32",
            "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"timing":timings,
            "scope":"Post-feedback action generation only; cached old latent available. New symbolic features precomputed (synthetic perturbation for cost only). Excludes environment, feature encoder, scoring and transport; no end-to-end serving claim. Prefix time is sunk and reported separately."}
    out=ROOT/"probe_output/feedback_timing.json";out.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v['median_ms'] for k,v in timings.items()},indent=2))


if __name__=="__main__":main()
