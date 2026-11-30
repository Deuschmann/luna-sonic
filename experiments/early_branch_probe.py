"""Frozen-policy diagnostic, not a dynamic-obstacle or asynchronous benchmark.

Run from repository root with the locked .venv, one visible GPU, and WANDB_MODE=disabled.
Estimates are recorded using the velocity from NFE 1, 2 and 5, BEFORE that Euler update.
Time runs noise(0) -> action(1). No extra velocity evaluations are used for estimates.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("WANDB_MODE", "disabled")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import flax.nnx as nnx
import imageio.v2 as imageio
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from kinetix.environment import env as kenv
from kinetix.environment import env_state as ks
from kinetix.render.renderer_pixels import make_render_pixels
from kinetix.util.saving import load_from_json_file
from model import FlowPolicy, ModelConfig, get_prefix_weights

# A batch-size change can select different TF32 kernels. Use FP32 matmuls for
# the branch-equivalence diagnostic and all of its timing comparators.
jax.config.update("jax_default_matmul_precision", "highest")


def cpu(x):
    return jax.device_get(x)


def measure(fn, *args, repeats=30):
    for _ in range(5):
        jax.block_until_ready(fn(*args))
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(1000 * (time.perf_counter() - start))
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}


def probe_level(name, args, out):
    print(f"Loading {name}", flush=True)
    level, static, params = load_from_json_file(str(ROOT / f"worlds/l/{name}.json"))
    env = kenv.make_kinetix_env_from_name("Kinetix-Symbolic-Continuous-v1", static_env_params=static)
    reset = jax.jit(lambda key: env.reset_to_level(key, level, params))
    obs, state = reset(jax.random.key(args.seed))
    obs_dim, action_dim = obs.shape[-1], env.action_space(params).shape[0]
    policy = FlowPolicy(obs_dim=obs_dim, action_dim=action_dim, config=ModelConfig(), rngs=nnx.Rngs(0))
    ckpt = ROOT / f"assets/bc/31/policies/worlds_l_{name}.pkl"
    # Trusted official rtc-assets checkpoint; never load user-supplied pickle files here.
    with ckpt.open("rb") as f:
        weights_dict = pickle.load(f)
    graph, weights = nnx.split(policy)
    weights.replace_by_pure_dict(weights_dict)
    policy = nnx.merge(graph, weights)
    n, steps, horizon = args.branches, args.flow_steps, policy.action_chunk_size
    dt = 1.0 / steps
    prefix_weights = get_prefix_weights(0, 4, horizon, "exp")

    def loss(actions, previous):
        return jnp.sum(jnp.linalg.norm(actions - previous, axis=-1) * prefix_weights, axis=-1)

    @jax.jit
    def trace(observation, noise):
        observations = jnp.repeat(observation[None], noise.shape[0], axis=0)
        def body(carry, _):
            x, tau = carry
            velocity = policy(observations, x, tau)
            estimate = x + (1 - tau) * velocity
            return (x + dt * velocity, tau + dt), estimate
        (final, _), estimates = jax.lax.scan(body, (noise, 0.0), None, length=steps)
        return final, estimates

    @jax.jit
    def sample(key, observation, count_noise):
        observations = jnp.repeat(observation[None], count_noise.shape[0], axis=0)
        return policy.action(key, observations, steps)

    def make_pruned(cut):
        @jax.jit
        def pruned(observation, noise, previous):
            observations = jnp.repeat(observation[None], n, axis=0)
            def first(carry, _):
                x, tau, estimate = carry
                velocity = policy(observations, x, tau)
                return (x + dt * velocity, tau + dt, x + (1 - tau) * velocity), None
            (x, tau, estimate), _ = jax.lax.scan(first, (noise, 0.0, noise), None, length=cut)
            chosen = jnp.argmin(loss(estimate, previous))
            x = jax.lax.dynamic_slice_in_dim(x, chosen, 1)
            def rest(carry, _):
                x, tau = carry
                velocity = policy(observation[None], x, tau)
                return (x + dt * velocity, tau + dt), None
            (final, _), _ = jax.lax.scan(rest, (x, tau), None, length=steps-cut)
            return final, chosen
        return pruned

    pruners = {i: make_pruned(i) for i in (1, 2)}

    @jax.jit
    def rollout(initial, actions):
        # Deterministic counterfactual rollouts, no action noise, terminal state held fixed.
        def body(carry, action):
            state, ended = carry
            _, candidate, reward, done, info = env.step_env(jax.random.key(0), state, action, params)
            new_state = jax.tree.map(lambda old, new: jnp.where(ended, old, new), state, candidate)
            reward = jnp.where(ended, 0., reward)
            return (new_state, ended | done), (new_state, reward, done & ~ended, info["distance"])
        (_, ended), (states, rewards, dones, distances) = jax.lax.scan(body, (initial, False), actions)
        first_end = jnp.where(jnp.any(dones), jnp.argmax(dones), horizon - 1)
        return states, rewards.sum(), distances[first_end], ended

    batch_rollout = jax.jit(jax.vmap(rollout, in_axes=(None, 0)))
    step_env = jax.jit(lambda st, act: env.step_env(jax.random.key(0), st, act, params))
    render = jax.jit(make_render_pixels(params, static.replace(screen_dim=(512, 512))))

    def render_frame(st):
        return np.asarray(cpu(render(st))).round().clip(0, 255).astype(np.uint8).transpose(1, 0, 2)[::-1]

    def position(st):
        # Green task object(s), not assumed to be the robot or an end effector.
        mask_p = (st.polygon_shape_roles == 1) & st.polygon.active
        mask_c = (st.circle_shape_roles == 1) & st.circle.active
        return ((st.polygon.position * mask_p[:, None]).sum(0) +
                (st.circle.position * mask_c[:, None]).sum(0)) / jnp.maximum(mask_p.sum()+mask_c.sum(), 1)

    positions = jax.jit(jax.vmap(jax.vmap(position)))
    previous = jnp.zeros((horizon, action_dim))
    rows, all_est, all_final, all_xy, all_obs = [], [], [], [], []
    video_frames = []
    selected_visual = None
    key = jax.random.key(args.seed)
    max_equivalence_error = 0.
    for index in range(args.states):
        key, noise_key = jax.random.split(key)
        noise = jax.random.normal(noise_key, (n, horizon, action_dim))
        final, estimates = trace(obs, noise)
        expected = sample(noise_key, obs, noise)
        np.testing.assert_allclose(cpu(final), cpu(expected), atol=1e-5, rtol=1e-5)
        final_states, rewards, distance, ended = batch_rollout(state, final)
        xy = np.asarray(cpu(positions(final_states)))
        final_np, estimates_np = np.asarray(cpu(final)), np.asarray(cpu(estimates))
        final_loss = np.asarray(cpu(loss(final, previous)))
        # This oracle score uses ground-truth physics, not an available <2ms scorer.
        physics_score = -1000 * np.asarray(cpu(rewards)) + np.asarray(cpu(distance))
        tri = np.triu_indices(n, 1)
        pair_final = np.linalg.norm(final_np[:, None] - final_np[None], axis=(2, 3))[tri]
        for cut in (1, 2, steps):
            pred = estimates[cut-1]
            early_loss = np.asarray(cpu(loss(pred, previous)))
            early_order = np.argsort(early_loss)
            _, pred_rewards, pred_dist, _ = batch_rollout(state, pred)
            pred_score = -1000 * np.asarray(cpu(pred_rewards)) + np.asarray(cpu(pred_dist))
            physics_order = np.argsort(pred_score)
            pair_early = np.linalg.norm(estimates_np[cut-1, :, None] - estimates_np[cut-1, None], axis=(2, 3))[tri]
            corr = float(spearmanr(pair_early, pair_final).statistic)
            if cut in pruners:
                pruned, chosen = pruners[cut](obs, noise, previous)
                error = float(np.max(np.abs(cpu(pruned[0]) - final_np[int(chosen)])))
                max_equivalence_error = max(max_equivalence_error, error)
                np.testing.assert_allclose(cpu(pruned[0]), final_np[int(chosen)], atol=2e-4, rtol=2e-4)
            rows.append({
                "state": index, "nfe": cut,
                "action_rmse": float(np.sqrt(np.mean((estimates_np[cut-1] - final_np)**2))),
                "pairwise_rank_correlation": corr if np.isfinite(corr) else None,
                "continuity_best_retained_top1": bool(early_order[0] == np.argmin(final_loss)),
                "continuity_best_retained_top2": bool(np.argmin(final_loss) in early_order[:2]),
                "continuity_regret": float(final_loss[early_order[0]] - final_loss.min()),
                "oracle_physics_regret": float(physics_score[physics_order[0]] - physics_score.min()),
                "oracle_physics_score_range": float(np.ptp(physics_score)),
                "final_action_pairwise_mean_distance": float(pair_final.mean()),
                "final_green_endpoint_max_separation": float(np.linalg.norm(xy[:, None, -1] - xy[None, :, -1], axis=-1).max()),
            })
        all_est.append(estimates_np)
        all_final.append(final_np)
        all_xy.append(xy)
        all_obs.append(cpu(obs))
        spread = rows[-1]["final_green_endpoint_max_separation"]
        if selected_visual is None or spread > selected_visual["spread"]:
            active_dims = np.zeros(action_dim, bool)
            motor_mask = np.asarray(cpu(state.joint.active & state.joint.motor_on &
                                        ~state.joint.is_fixed_joint & ~state.motor_auto))
            active_dims[np.asarray(cpu(state.motor_bindings))[motor_mask]] = True
            active_dims[static.num_motor_bindings + np.asarray(cpu(state.thruster_bindings))[
                np.asarray(cpu(state.thruster.active))]] = True
            selected_visual = {"state_index": index, "spread": spread,
                "frame": render_frame(state), "xy": xy, "estimates": estimates_np,
                "final": final_np, "initial_xy": np.asarray(cpu(position(state))),
                "branch_states": cpu(final_states), "active_action_dims": np.flatnonzero(active_dims)}
        # Visit states using one randomly sampled branch, execute 4 actions.
        stopped = False
        for action in final[0, :4]:
            video_frames.append(render_frame(state))
            obs, state, _, done, _ = step_env(state, action)
            if bool(done):
                obs, state = reset(jax.random.fold_in(key, index))
                previous = jnp.zeros_like(previous)
                stopped = True
                break
        if not stopped:
            previous = jnp.concatenate([final[0, 4:], jnp.zeros((4, action_dim))], axis=0)
        print(f"  {name}: state {index+1}/{args.states}, endpoint spread={spread:.4f}", flush=True)

    print(f"  {name}: benchmarking compiled inference", flush=True)
    single_noise = noise[:1]
    timing = {"single_branch": measure(sample, noise_key, obs, single_noise),
              "all_branches": measure(sample, noise_key, obs, noise)}
    for cut, fn in pruners.items():
        # Include random-noise generation, as in upstream action/RTC/BID timings.
        timed_pruner = jax.jit(lambda key, ob, prev, fn=fn:
                              fn(ob, jax.random.normal(key, (n, horizon, action_dim)), prev))
        timing[f"prune_at_nfe_{cut}"] = measure(timed_pruner, noise_key, obs, previous)
    rtc = jax.jit(lambda key, ob, prev: policy.realtime_action(key, ob[None], steps, prev[None], 0, 4, "exp", 5.0))
    bid = jax.jit(lambda key, ob, prev: policy.bid_action(key, ob[None], steps, prev[None], 0, 4, n))
    timing["rtc_delay0_prefix4"] = measure(rtc, noise_key, obs, previous)
    timing["bid_backward_only"] = measure(bid, noise_key, obs, previous)
    aggregates = {}
    for cut in (1, 2, steps):
        subset = [r for r in rows if r["nfe"] == cut]
        aggregates[str(cut)] = {k: float(np.mean([r[k] for r in subset if r[k] is not None]))
                              for k in subset[0] if k not in ("state", "nfe")}
    summary = {"level": name, "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
               "observation_dim": obs_dim, "action_dim": action_dim, "states": args.states,
               "branches": n, "flow_steps": steps, "horizon": horizon,
               "aggregate": aggregates, "inference_timing": timing,
               "pruned_vs_full_max_abs_error": max_equivalence_error,
               "visual_state": selected_visual["state_index"], "rows": rows}
    (out / f"{name}.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    np.savez_compressed(out / f"{name}_samples.npz", estimates=all_est, final=all_final, green_xy=all_xy, obs=all_obs)
    imageio.mimsave(out / f"{name}_rollout.gif", video_frames, duration=100, loop=0)
    draw(name, selected_visual, aggregates, timing, out)
    # 8 synchronized panels show counterfactual executions from exactly the same state.
    branch_states = selected_visual["branch_states"]
    mosaic = []
    from PIL import Image, ImageDraw
    for t in range(horizon):
        tiles = []
        for k in range(n):
            frame = render_frame(jax.tree.map(lambda x: jnp.asarray(x[k, t]), branch_states))
            tile = Image.fromarray(frame).resize((256, 256))
            ImageDraw.Draw(tile).text((8, 8), f"Branch {k+1} | step {t+1}/8", fill="black")
            tiles.append(np.asarray(tile))
        while len(tiles) % 4:
            tiles.append(np.full_like(tiles[0], 255))
        mosaic.append(np.concatenate([np.concatenate(tiles[i:i+4], axis=1) for i in range(0, len(tiles), 4)], axis=0))
    imageio.mimsave(out / f"{name}_branches.gif", mosaic, duration=220, loop=0)
    return summary


def draw(name, data, aggregate, timing, out):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    colors = plt.cm.tab10(np.arange(data["final"].shape[0]))
    # Only display a dimension that actually actuates this level. In particular,
    # the lunar lander has only thrusters (4,5); motor dimension 0 is irrelevant.
    active_dims = data["active_action_dims"]
    dim = int(active_dims[np.argmax(np.var(data["final"][..., active_dims], axis=(0, 1)))])
    for col, nfe in enumerate((1, 2, data["estimates"].shape[0])):
        ax = axes[0, col]
        for k, color in enumerate(colors):
            ax.plot(data["estimates"][nfe-1, k, :, dim], color=color, label=f"B{k+1}")
            ax.plot(data["final"][k, :, dim], "--", color=color, alpha=.35)
        ax.set(title=f"After velocity call {nfe}: endpoint estimate", xlabel="Action index in chunk", ylabel=f"Action dimension {dim}")
        ax.grid(alpha=.2)
    axes[0, 0].legend(ncol=4, fontsize=7)
    axes[1, 0].imshow(data["frame"])
    axes[1, 0].set(title=f"{name}: sampled state {data['state_index']}")
    axes[1, 0].axis("off")
    for k, color in enumerate(colors):
        xy = np.concatenate([data["initial_xy"][None], data["xy"][k]], axis=0)
        axes[1, 1].plot(xy[:, 0], xy[:, 1], "o-", color=color, ms=2)
    axes[1, 1].set(title="Green task object: actual physics rollout", xlabel="World x", ylabel="World y")
    axes[1, 1].axis("equal")
    axes[1, 1].grid(alpha=.2)
    cuts = list(aggregate)
    axes[1, 2].plot(cuts, [aggregate[c]["continuity_best_retained_top1"] for c in cuts], "o-", label="Keep 1")
    axes[1, 2].plot(cuts, [aggregate[c]["continuity_best_retained_top2"] for c in cuts], "o-", label="Keep 2")
    axes[1, 2].set(ylim=(-.03, 1.05), xlabel="Velocity calls before selection", ylabel="Fraction retaining final continuity winner", title="Continuity selection agreement (not task success)")
    axes[1, 2].legend()
    axes[1, 2].grid(alpha=.2)
    fig.suptitle("Frozen RTC policy | N=8 | 5 Euler steps | solid=estimate, dashed=final\nDiagnostic only: no dynamic obstacle, no delayed observation, no mode labels", fontsize=13)
    fig.savefig(out / f"{name}_probe.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", type=int, default=16)
    parser.add_argument("--branches", type=int, default=8)
    parser.add_argument("--flow-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--levels", nargs="+", default=["grasp_easy", "hard_lunar_lander"])
    parser.add_argument("--output", default="probe_output/initial")
    args = parser.parse_args()
    assert args.flow_steps >= 3 and args.branches >= 2 and args.states >= 1
    os.chdir(ROOT)
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    print(f"Devices: {jax.devices()}", flush=True)
    metadata = {"args": vars(args), "jax": jax.__version__,
                "devices": [{"device": str(d), "kind": d.device_kind, "platform": d.platform} for d in jax.devices()],
                "upstream_commit": subprocess.check_output(["git", "merge-base", "HEAD", "origin/HEAD"], text=True).strip(),
                "code_parent_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "matmul_precision": "highest",
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "scope": "Static-state diagnostic. Consecutive states are correlated. No task-mode labels or dynamic-event test. Timing is action-model-only, excluding vision/physics/encoding. Physics scoring is oracle-only."}
    if jax.default_backend() == "gpu":
        metadata["system_cudnn_version"] = ctypes.CDLL("libcudnn.so.9").cudnnGetVersion()
    metadata["results"] = [probe_level(name, args, out) for name in args.levels]
    (out / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
