"""Matched-state ablations: action estimates, exact dynamics, task proxy, and continuation.

Replays saved actions to recover exactly the original states. Uses exact Kinetix
dynamics (no learned dynamics model). Long outcome is conditional on this policy
and two matched continuation-noise seeds, not ground-truth optimal task value.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("WANDB_MODE", "disabled")
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from kinetix.environment import env as kenv
from kinetix.util.saving import load_from_json_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import FlowPolicy, ModelConfig, get_prefix_weights
jax.config.update("jax_default_matmul_precision", "highest")


def corr(a, b):
    if np.ptp(a) < 1e-8 or np.ptp(b) < 1e-8:
        return None
    return float(spearmanr(a, b).statistic)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="probe_output/cpu_initial")
    parser.add_argument("--output", default="probe_output/diagnosis")
    parser.add_argument("--continuation-steps", type=int, default=56)
    parser.add_argument("--states", type=int, default=16)
    args = parser.parse_args()
    assert args.continuation_steps % 4 == 0
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads((ROOT / args.input / "summary.json").read_text())
    seed = source["args"]["seed"]
    result = {"args": vars(args), "seed": seed, "jax": jax.__version__,
              "devices": [str(d) for d in jax.devices()],
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "parent_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "scope": "Exact deterministic simulator, static observations, correlated saved states; no learned model and no asynchronous event. Two matched continuation-noise seeds. Full horizon is 8 plus continuation_steps.",
              "results": {}}
    for name in source["args"]["levels"]:
        print(f"Loading {name}", flush=True)
        data = np.load(ROOT / args.input / f"{name}_samples.npz")
        original = json.loads((ROOT / args.input / f"{name}.json").read_text())
        level, static, params = load_from_json_file(str(ROOT / f"worlds/l/{name}.json"))
        env = kenv.make_kinetix_env_from_name("Kinetix-Symbolic-Continuous-v1", static_env_params=static)
        reset = jax.jit(lambda key: env.reset_to_level(key, level, params))
        one_step = jax.jit(lambda state, action: env.step_env(jax.random.key(0), state, action, params))
        obs, state = reset(jax.random.key(seed))
        n, horizon, dim = data["final"].shape[1:]
        policy = FlowPolicy(obs_dim=obs.shape[-1], action_dim=dim, config=ModelConfig(), rngs=nnx.Rngs(0))
        with (ROOT / f"assets/bc/31/policies/worlds_l_{name}.pkl").open("rb") as f:
            graph, weights = nnx.split(policy)
            weights.replace_by_pure_dict(pickle.load(f))
            policy = nnx.merge(graph, weights)

        def single_roll(carry, actions):
            def body(carry, action):
                state, ended, total, succeeded, failed, distance = carry
                _, next_state, reward, done, info = env.step_env(jax.random.key(0), state, action, params)
                next_state = jax.tree.map(lambda old, new: jnp.where(ended, old, new), state, next_state)
                reward = jnp.where(ended, 0., reward)
                distance = jnp.where(ended, distance, info["distance"])
                return (next_state, ended | done, total + reward, succeeded | (reward > 0),
                        failed | (reward < 0), distance), None
            return jax.lax.scan(body, carry, actions)[0]
        batch_roll = jax.jit(jax.vmap(single_roll))

        @jax.jit
        def continue_actions(states, key):
            observations = jax.vmap(env.get_obs)(states)
            # Common random numbers: all branches receive exactly the same noise
            # for a given continuation step; actions differ due to their states.
            return jax.vmap(lambda ob: policy.action(key, ob[None], 5)[0])(observations)[:, :4]

        def start(initial, actions):
            states = jax.tree.map(lambda x: jnp.broadcast_to(x, (n,) + x.shape), initial)
            carry = (states, jnp.zeros(n, bool), jnp.zeros(n), jnp.zeros(n, bool),
                     jnp.zeros(n, bool), jnp.zeros(n))
            return batch_roll(carry, jnp.asarray(actions))

        def effective(actions, initial):
            active = np.zeros(dim, bool)
            motors = np.asarray(initial.joint.active & initial.joint.motor_on &
                                ~initial.joint.is_fixed_joint & ~initial.motor_auto)
            active[np.asarray(initial.motor_bindings)[motors]] = True
            active[static.num_motor_bindings + np.asarray(initial.thruster_bindings)[np.asarray(initial.thruster.active)]] = True
            actions = np.clip(actions, -1, 1).copy()
            actions[..., static.num_motor_bindings:] = np.clip(actions[..., static.num_motor_bindings:], 0, 1)
            return actions * active, active

        rows, states_info, raw = [], [], []
        previous = np.zeros((horizon, dim), np.float32)
        key = jax.random.key(seed)
        prefix = np.asarray(get_prefix_weights(0, 4, horizon, "exp"))
        max_replay_error = 0.
        for index in range(min(args.states, len(data["obs"]))):
            key, _ = jax.random.split(key)
            max_replay_error = max(max_replay_error, float(np.max(np.abs(np.asarray(obs)-data["obs"][index]))))
            np.testing.assert_allclose(np.asarray(obs), data["obs"][index], atol=2e-5, rtol=2e-5)
            final = data["final"][index]
            estimates = data["estimates"][index]
            full_carry = start(state, final)
            full_reward, full_distance = np.asarray(full_carry[2]), np.asarray(full_carry[5])
            full_score = -1000 * full_reward + full_distance
            eff_final, active = effective(final, state)
            eff_prev, _ = effective(previous, state)
            long_success, long_failure, long_distance = [], [], []
            for cont_seed in (0, 1):
                carry = full_carry
                rng = jax.random.fold_in(jax.random.key(seed + 1000 + cont_seed), index)
                for _ in range(args.continuation_steps // 4):
                    rng, continuation_key = jax.random.split(rng)
                    actions = continue_actions(carry[0], continuation_key)
                    carry = batch_roll(carry, actions)
                long_success.append(np.asarray(carry[3], np.float32))
                long_failure.append(np.asarray(carry[4], np.float32))
                long_distance.append(np.asarray(carry[5]))
            success = np.mean(long_success, axis=0)
            failure = np.mean(long_failure, axis=0)
            final_cont = np.sum(np.linalg.norm(final-previous, axis=-1)*prefix, axis=-1)
            best_short = int(np.argmin(full_score))
            state_info = {"state": index, "timestep": int(state.timestep), "active_action_dims": np.flatnonzero(active).tolist(),
                          "short_score_range": float(np.ptp(full_score)), "short_reward_range": float(np.ptp(full_reward)),
                          "success_any_candidate": bool(np.max(success) > 0), "success_candidates_differ": bool(np.ptp(success) > 0),
                          "long_success_random": float(success.mean()), "long_success_best_in_pool": float(success.max()),
                          "long_success_short_oracle": float(success[best_short]),
                          "long_success_full_continuity": float(success[np.argmin(final_cont)]),
                          "full_short_score_vs_success_rank_correlation": corr(-full_score, success)}
            states_info.append(state_info)
            state_raw = {"state": index, "final_short_score": full_score.tolist(), "final_short_reward": full_reward.tolist(),
                         "continuation_success_by_seed": np.asarray(long_success).tolist(),
                         "continuation_failure_by_seed": np.asarray(long_failure).tolist(),
                         "continuation_distance_by_seed": np.asarray(long_distance).tolist(), "cuts": []}
            for cut in range(1, 6):
                pred = estimates[cut-1]
                pred_carry = start(state, pred)
                pred_score = -1000*np.asarray(pred_carry[2]) + np.asarray(pred_carry[5])
                eff_pred, _ = effective(pred, state)
                # Oracle amplitude ablation: final magnitude is unavailable online.
                pred_norm = np.linalg.norm(pred, axis=(1, 2))
                final_norm = np.linalg.norm(final, axis=(1, 2))
                corrected = pred * (final_norm/np.maximum(pred_norm, 1e-8))[:, None, None]
                corrected_carry = start(state, corrected)
                corrected_score = -1000*np.asarray(corrected_carry[2]) + np.asarray(corrected_carry[5])
                continuity = np.sum(np.linalg.norm(pred-previous, axis=-1)*prefix, axis=-1)
                active_cont = np.sum(np.linalg.norm(eff_pred-eff_prev, axis=-1)*prefix, axis=-1)
                scores = {"continuity": continuity, "active_continuity": active_cont,
                          "exact_dynamics": pred_score, "oracle_amplitude_dynamics": corrected_score}
                selected = {k: int(np.argmin(v)) for k, v in scores.items()}
                cosine = np.sum(eff_pred*eff_final, axis=(1, 2))/np.maximum(
                    np.linalg.norm(eff_pred, axis=(1, 2))*np.linalg.norm(eff_final, axis=(1, 2)), 1e-8)
                row = {"state": index, "nfe": cut,
                       "raw_action_rmse": float(np.sqrt(np.mean((pred-final)**2))),
                       "effective_action_rmse": float(np.sqrt(np.mean((eff_pred[..., active]-eff_final[..., active])**2))),
                       "effective_direction_cosine": float(cosine.mean()),
                       "effective_norm_ratio": float(np.mean(np.linalg.norm(eff_pred, axis=(1, 2))/np.maximum(np.linalg.norm(eff_final, axis=(1, 2)), 1e-8))),
                       "predicted_short_score_rank_correlation": corr(pred_score, full_score),
                       "predicted_terminal_outcome_match": float(np.mean(np.asarray(pred_carry[2]) == full_reward)),
                       "dynamics_top2_best_short_retained": bool(best_short in np.argsort(pred_score)[:2]),
                       "dynamics_top2_best_long_success_retained": bool(success[np.argsort(pred_score)[:2]].max() >= success.max()),
                       "methods": {}}
                for method, chosen in selected.items():
                    regret = float(full_score[chosen]-full_score.min())
                    row["methods"][method] = {"chosen": chosen, "short_regret": regret,
                        "normalized_short_regret": regret/max(float(np.ptp(full_score)), 1e-8),
                        "short_near_optimal_5pct": bool(regret <= 0.05*float(np.ptp(full_score)) + 1e-6),
                        "short_best_hit": bool(chosen == best_short),
                        "short_reward_loss": float(full_reward.max()-full_reward[chosen]),
                        "long_success": float(success[chosen]), "long_failure": float(failure[chosen]),
                        "long_success_regret": float(success.max()-success[chosen])}
                # Check original oracle scoring has been exactly reproduced.
                if cut in (1, 2, 5):
                    ref = next(r for r in original["rows"] if r["state"] == index and r["nfe"] == cut)
                    np.testing.assert_allclose(row["methods"]["exact_dynamics"]["short_regret"], ref["oracle_physics_regret"], atol=2e-4, rtol=2e-4)
                rows.append(row)
                state_raw["cuts"].append({"nfe": cut, "predicted_short_score": pred_score.tolist(),
                                          "amplitude_corrected_score": corrected_score.tolist(),
                                          "continuity_score": continuity.tolist(), "active_continuity_score": active_cont.tolist()})
            raw.append(state_raw)
            print(f"{name} {index+1}/{args.states}: active={np.flatnonzero(active).tolist()}, success pool={success.max():.1f}, short-oracle={success[best_short]:.1f}", flush=True)
            stopped = False
            for action in final[0, :4]:
                obs, state, _, done, _ = one_step(state, jnp.asarray(action))
                if bool(done):
                    obs, state = reset(jax.random.fold_in(key, index))
                    previous = np.zeros_like(previous)
                    stopped = True
                    break
            if not stopped:
                previous = np.concatenate([final[0, 4:], np.zeros((4, dim), np.float32)])
        aggregate = {}
        for cut in range(1, 6):
            group = [r for r in rows if r["nfe"] == cut]
            avg = {k: float(np.mean([r[k] for r in group if r[k] is not None]))
                   for k in group[0] if k not in ("state", "nfe", "methods")}
            avg["methods"] = {method: {k: float(np.mean([r["methods"][method][k] for r in group]))
                                       for k in group[0]["methods"][method] if k != "chosen"}
                              for method in group[0]["methods"]}
            aggregate[str(cut)] = avg
        final_result = {"max_observation_replay_error": max_replay_error, "aggregate": aggregate,
                        "states": states_info, "rows": rows, "raw": raw}
        result["results"][name] = final_result
        (output/"diagnosis.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        plot(name, final_result, output)
    print(f"Saved {output}", flush=True)


def plot(name, result, output):
    a = result["aggregate"]
    x = np.arange(1, 6)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    axes[0, 0].plot(x, [a[str(i)]["effective_direction_cosine"] for i in x], "o-", label="Direction cosine")
    axes[0, 0].plot(x, [a[str(i)]["effective_norm_ratio"] for i in x], "o-", label="Action magnitude ratio")
    magnitude_max = max(a[str(i)]["effective_norm_ratio"] for i in x)
    axes[0, 0].set(title="Executed-action estimate vs final", ylim=(0, max(1.1, magnitude_max + .08)))
    labels = {"continuity": "Continuity", "active_continuity": "Active-action continuity",
              "exact_dynamics": "Exact dynamics", "oracle_amplitude_dynamics": "Exact dynamics + oracle magnitude"}
    for method, label in labels.items():
        axes[0, 1].plot(x, [a[str(i)]["methods"][method]["normalized_short_regret"] for i in x], "o-", label=label)
        axes[1, 0].plot(x, [a[str(i)]["methods"][method]["long_success"] for i in x], "o-", label=label)
    axes[0, 1].set(title="Regret on final 8-step physics score", ylabel="Regret / candidate score range", ylim=(-.03, 1.03))
    states = result["states"]
    for field, label, color in [("long_success_random", "Random candidate", "grey"),
                                ("long_success_best_in_pool", "Best observed continuation (oracle)", "black"),
                                ("long_success_short_oracle", "Final 8-step score winner", "red")]:
        axes[1, 0].axhline(np.mean([s[field] for s in states]), color=color, linestyle="--", label=label)
    axes[1, 0].set(title="Success within 64 steps, same follow-up policy", ylabel="Mean over states and 2 matched seeds", ylim=(-.03, 1.03))
    axes[1, 1].plot(x, [a[str(i)]["methods"]["exact_dynamics"]["short_best_hit"] for i in x], "o-", label="Exact best identity")
    axes[1, 1].plot(x, [a[str(i)]["methods"]["exact_dynamics"]["short_near_optimal_5pct"] for i in x], "o-", label="Within 5% of score range")
    axes[1, 1].set(title="Exact winner vs near-optimal selection", ylim=(-.03, 1.03))
    for ax in axes.flat:
        ax.set_xlabel("Velocity calls before pruning")
        ax.set_xticks(x)
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.suptitle(f"{name}: matched-candidate root-cause diagnostic\n16 correlated states; exact simulator; no learned world model or dynamic event")
    fig.savefig(output/f"{name}_diagnosis.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
