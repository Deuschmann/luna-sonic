"""Isolated GPU action-model timing using observations from the CPU physics probe.

No physics/renderer compilation on GPU; no VLM or end-to-end latency claims.
"""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import FlowPolicy, ModelConfig, get_prefix_weights

jax.config.update("jax_default_matmul_precision", "highest")


def measure(fn, key, obs, previous):
    for _ in range(5):
        jax.block_until_ready(fn(key, obs, previous))
    samples = []
    for _ in range(30):
        start = time.perf_counter()
        jax.block_until_ready(fn(key, obs, previous))
        samples.append((time.perf_counter()-start)*1000)
    return {"median_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95)), "samples_ms": samples}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="probe_output/cpu_initial")
    parser.add_argument("--output", default="probe_output/gpu_timing.json")
    args = parser.parse_args()
    assert jax.default_backend() == "gpu", "GPU required; no silent CPU fallback"
    output = {"devices": [d.device_kind for d in jax.devices()], "jax": jax.__version__,
              "system_cudnn_version": ctypes.CDLL("libcudnn.so.9").cudnnGetVersion(),
              "precision": "highest/FP32", "noise_included": True, "warmups": 5, "repeats": 30,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "code_parent_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "scope": "Action model only, preloaded symbolic observation, zero previous prefix; no physics, rendering, vision or transport in timing.", "levels": {}}
    print(output["devices"], flush=True)
    for name in ("grasp_easy", "hard_lunar_lander"):
        data = np.load(ROOT / args.input / f"{name}_samples.npz")
        obs = jnp.asarray(data["obs"][0])
        action_dim = data["final"].shape[-1]
        policy = FlowPolicy(obs_dim=obs.shape[-1], action_dim=action_dim, config=ModelConfig(), rngs=nnx.Rngs(0))
        checkpoint = ROOT / f"assets/bc/31/policies/worlds_l_{name}.pkl"
        with checkpoint.open("rb") as f:
            weights_dict = pickle.load(f)
        graph, weights = nnx.split(policy)
        weights.replace_by_pure_dict(weights_dict)
        policy = nnx.merge(graph, weights)
        prefix = get_prefix_weights(0, 4, 8, "exp")
        previous = jnp.zeros((8, action_dim))
        key = jax.random.key(20261130)

        def make_pruned(cut):
            @jax.jit
            def pruned(key, ob, prev):
                noise = jax.random.normal(key, (8, 8, action_dim))
                observations = jnp.repeat(ob[None], 8, axis=0)
                def first(carry, _):
                    x, t, estimate = carry
                    v = policy(observations, x, t)
                    return (x + 0.2*v, t + 0.2, x + (1-t)*v), None
                (x, t, estimate), _ = jax.lax.scan(first, (noise, 0., noise), None, length=cut)
                idx = jnp.argmin(jnp.sum(jnp.linalg.norm(estimate-prev, axis=-1)*prefix, axis=-1))
                x = jax.lax.dynamic_slice_in_dim(x, idx, 1)
                def rest(carry, _):
                    x, t = carry
                    return (x+0.2*policy(ob[None], x, t), t+0.2), None
                (final, _), _ = jax.lax.scan(rest, (x, t), None, length=5-cut)
                return final, idx
            return pruned

        methods = {
            "single_branch": jax.jit(lambda key, ob, prev: policy.action(key, ob[None], 5)),
            "all_8_branches": jax.jit(lambda key, ob, prev: policy.action(key, jnp.repeat(ob[None], 8, axis=0), 5)),
            "prune_at_nfe_1": make_pruned(1), "prune_at_nfe_2": make_pruned(2),
            "rtc_delay0_prefix4": jax.jit(lambda key, ob, prev: policy.realtime_action(key, ob[None], 5, prev[None], 0, 4, "exp", 5.)),
            "bid_backward_only": jax.jit(lambda key, ob, prev: policy.bid_action(key, ob[None], 5, prev[None], 0, 4, 8)),
        }
        # Independent reference: unmodified upstream action sampler, same seeded noise.
        max_error = 0.
        for ob in data["obs"]:
            full = np.asarray(methods["all_8_branches"](key, jnp.asarray(ob), previous))
            for cut in (1, 2):
                pruned, idx = methods[f"prune_at_nfe_{cut}"](key, jnp.asarray(ob), previous)
                max_error = max(max_error, float(np.max(np.abs(np.asarray(pruned[0])-full[int(idx)]))))
                np.testing.assert_allclose(np.asarray(pruned[0]), full[int(idx)], atol=2e-4, rtol=2e-4)
        print(f"{name}: {len(data['obs'])} observations checked, max error {max_error:.3g}", flush=True)
        results = {"max_pruned_vs_upstream_abs_error": max_error,
                   "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "timing": {}}
        for label, fn in methods.items():
            results["timing"][label] = measure(fn, key, obs, previous)
            print(name, label, results["timing"][label]["median_ms"], flush=True)
        output["levels"][name] = results
        (ROOT / args.output).write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
