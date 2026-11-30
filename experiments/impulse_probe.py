"""Controlled impulse experiments on frozen Kinetix flow candidates.

Physics impulses occur after the old observation and before candidate execution.
This isolates stale-candidate coverage and selection, not wall-clock async serving.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("MPLBACKEND", "Agg")
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from kinetix.environment import env as kenv
from kinetix.util.saving import load_from_json_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model import FlowPolicy, ModelConfig, get_prefix_weights
jax.config.update("jax_default_matmul_precision", "highest")


class Experiment:
    def __init__(self, name="hard_lunar_lander"):
        self.name = name
        self.level, self.static, self.params = load_from_json_file(str(ROOT / f"worlds/l/{name}.json"))
        self.env = kenv.make_kinetix_env_from_name("Kinetix-Symbolic-Continuous-v1", static_env_params=self.static)
        self.reset = jax.jit(lambda key: self.env.reset_to_level(key, self.level, self.params))
        self.step = jax.jit(lambda state, action: self.env.step_env(jax.random.key(0), state, action, self.params))
        obs, _ = self.reset(jax.random.key(0))
        self.policy = FlowPolicy(obs_dim=obs.size, action_dim=6, config=ModelConfig(), rngs=nnx.Rngs(0))
        self.checkpoint = ROOT / f"assets/bc/31/policies/worlds_l_{name}.pkl"
        motor_mask = (np.asarray(self.level.joint.active) & np.asarray(self.level.joint.motor_on)
                      & (np.asarray(self.level.joint.motor_power) > 0) & ~np.asarray(self.level.motor_auto))
        thruster_mask = np.asarray(self.level.thruster.active) & (np.asarray(self.level.thruster.power) > 0)
        self.active_motor_dims = tuple(sorted(set(np.asarray(self.level.motor_bindings)[motor_mask].astype(int).tolist())))
        self.active_thruster_dims = tuple(sorted(set(
            (self.static.num_motor_bindings + np.asarray(self.level.thruster_bindings)[thruster_mask])
            .astype(int).tolist())))
        self.action_dims = self.active_motor_dims + self.active_thruster_dims
        assert self.action_dims, f"No controllable action dimensions in {name}"
        with self.checkpoint.open("rb") as f:
            graph, weights = nnx.split(self.policy)
            weights.replace_by_pure_dict(pickle.load(f))
            self.policy = nnx.merge(graph, weights)
        self.prefix = np.asarray(get_prefix_weights(0, 4, 8, "exp"))

        @jax.jit
        def trace(key, old_obs, new_obs, switch_at):
            noise = jax.random.normal(key, (8, 8, 6))
            def body(carry, index):
                actions, tau = carry
                observation = jnp.where(index >= switch_at, new_obs, old_obs)
                velocity = self.policy(jnp.repeat(observation[None], 8, axis=0), actions, tau)
                estimate = actions + (1-tau)*velocity
                return (actions + .2*velocity, tau + .2), estimate
            (final, _), estimates = jax.lax.scan(body, (noise, 0.), jnp.arange(5))
            return final, estimates
        self.trace = trace

        @jax.jit
        def fresh_three(key, observation):
            noise = jax.random.normal(key, (8, 8, 6))
            observations = jnp.repeat(observation[None], 8, axis=0)
            def body(carry, _):
                actions, tau = carry
                velocity = self.policy(observations, actions, tau)
                return (actions + velocity/3, tau + 1/3), actions + (1-tau)*velocity
            (final, _), estimates = jax.lax.scan(body, (noise, 0.), None, length=3)
            return final, estimates
        self.fresh_three = fresh_three

        def advance_one(carry, actions):
            def body(carry, action):
                state, ended, total, succeeded, failed, distance = carry
                _, candidate, reward, done, info = self.env.step_env(jax.random.key(0), state, action, self.params)
                candidate = jax.tree.map(lambda old, new: jnp.where(ended, old, new), state, candidate)
                reward = jnp.where(ended, 0., reward)
                return (candidate, ended | done, total + reward, succeeded | (reward > 0),
                        failed | (reward < 0), jnp.where(ended, distance, info["distance"])), None
            return jax.lax.scan(body, carry, actions)[0]
        self.advance = jax.jit(jax.vmap(advance_one))

        @jax.jit
        def continuation(states, key):
            observations = jax.vmap(self.env.get_obs)(states)
            return jax.vmap(lambda ob: self.policy.action(key, ob[None], 5)[0])(observations)[:, :4]
        self.continuation = continuation

    def impulse(self, state, dvx):
        delta = jnp.array([dvx, 0.], dtype=jnp.float32)
        mp = (state.polygon_shape_roles == 1) & state.polygon.active & (state.polygon.inverse_mass > 0)
        mc = (state.circle_shape_roles == 1) & state.circle.active & (state.circle.inverse_mass > 0)
        assert int(mp.sum()+mc.sum()) > 0
        return state.replace(polygon=state.polygon.replace(velocity=state.polygon.velocity + mp[:, None]*delta),
                             circle=state.circle.replace(velocity=state.circle.velocity + mc[:, None]*delta))

    def start(self, initial, actions):
        n = actions.shape[0]
        states = jax.tree.map(lambda x: jnp.broadcast_to(x, (n,)+x.shape), initial)
        return self.advance((states, jnp.zeros(n, bool), jnp.zeros(n), jnp.zeros(n, bool),
                             jnp.zeros(n, bool), jnp.zeros(n)), jnp.asarray(actions))

    @staticmethod
    def score(carry):
        return -1000*np.asarray(carry[2]) + np.asarray(carry[5])

    def evaluate(self, initial, actions, case_seed, seeds=1, steps=64):
        first = self.start(initial, actions)
        success, failure, ended, times = [], [], [], []
        for seed in range(seeds):
            carry = first
            rng = jax.random.key(case_seed + 100003*seed)
            for _ in range((steps-8)//4):
                rng, noise_key = jax.random.split(rng)
                carry = self.advance(carry, self.continuation(carry[0], noise_key))
            success.append(np.asarray(carry[3], int).tolist())
            failure.append(np.asarray(carry[4], int).tolist())
            ended.append(np.asarray(carry[1], int).tolist())
            times.append((np.asarray(carry[0].timestep)-int(initial.timestep)).tolist())
        return {"short_score": self.score(first).tolist(), "success": success, "failure": failure,
                "ended": ended, "steps_to_terminal_or_horizon": times}

    def continuity(self, actions, previous):
        return np.sum(np.linalg.norm(np.asarray(actions)-previous, axis=-1)*self.prefix, axis=-1)

    def original_states(self, indices):
        data = np.load(ROOT / f"probe_output/cpu_initial/{self.name}_samples.npz")
        obs, state = self.reset(jax.random.key(20261130))
        key = jax.random.key(20261130)
        previous = np.zeros((8, 6), np.float32)
        for index in range(max(indices)+1):
            key, noise_key = jax.random.split(key)
            np.testing.assert_allclose(np.asarray(obs), data["obs"][index], atol=1e-6)
            final = data["final"][index]
            if index in indices:
                yield index, obs, state, previous.copy(), noise_key, final, data["estimates"][index]
            stopped = False
            for action in final[0, :4]:
                obs, state, _, done, _ = self.step(state, jnp.asarray(action))
                if bool(done):
                    obs, state = self.reset(jax.random.fold_in(key, index))
                    previous = np.zeros_like(previous)
                    stopped = True
                    break
            if not stopped:
                previous = np.concatenate([final[0, 4:], np.zeros((4, 6), np.float32)])

    def new_states(self, trajectory_seed, indices):
        obs, state = self.reset(jax.random.key(trajectory_seed))
        key = jax.random.key(trajectory_seed)
        previous = np.zeros((8, 6), np.float32)
        for index in range(max(indices)+1):
            key, noise_key = jax.random.split(key)
            final, estimates = self.trace(noise_key, obs, obs, 5)
            final, estimates = np.asarray(final), np.asarray(estimates)
            if index in indices:
                yield index, obs, state, previous.copy(), noise_key, final, estimates
            stopped = False
            for action in final[0, :4]:
                obs, state, _, done, _ = self.step(state, jnp.asarray(action))
                if bool(done):
                    obs, state = self.reset(jax.random.fold_in(key, index))
                    previous = np.zeros_like(previous)
                    stopped = True
                    break
            if not stopped:
                previous = np.concatenate([final[0, 4:], np.zeros((4, 6), np.float32)])


def summarize_case(case):
    pools = {}
    for name, data in case["pools"].items():
        probability = np.mean(data["success"], axis=0)
        pools[name] = {"uniform_success": float(probability.mean()), "best_in_pool": float(probability.max()),
                       "worst_in_pool": float(probability.min()), "mixed": bool(np.ptp(probability)>0),
                       "all_failed_to_succeed": bool(probability.max()==0)}
    methods = {}
    for name, selection in case["selections"].items():
        p = np.mean(case["pools"][selection["pool"]]["success"], axis=0)
        methods[name] = float(p[selection["index"]])
    return {"pools": pools, "methods": methods}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="hard_lunar_lander")
    parser.add_argument("--indices", nargs="+", type=int, default=[0, 4, 8, 12])
    parser.add_argument("--impulses", nargs="+", type=float, default=[-4, -2, -1, -.5, 0, .5, 1, 2, 4])
    parser.add_argument("--trajectory-seeds", nargs="+", type=int, default=[-1])
    parser.add_argument("--pools", nargs="+", default=["old"], choices=["old", "fresh", "refresh", "fresh3"])
    parser.add_argument("--continuation-seeds", type=int, default=1)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--output", default="probe_output/impulse_pilot")
    args = parser.parse_args()
    assert "old" in args.pools and args.steps >= 8 and (args.steps-8) % 4 == 0
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    exp = Experiment(args.level)
    result = {"args": vars(args), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "parent_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "checkpoint_sha256": hashlib.sha256(exp.checkpoint.read_bytes()).hexdigest(),
              "devices": [str(d) for d in jax.devices()], "cases": [],
              "protocol": "Horizontal velocity impulse on active movable green bodies after old observation, before execution. Same sampled noise across candidate generation variants. Exact physics scoring; shared continuation noise across branches, pools and impulse strengths. No learned world model or wall-clock delay."}
    for trajectory_seed in args.trajectory_seeds:
        cases = exp.original_states(args.indices) if trajectory_seed == -1 else exp.new_states(trajectory_seed, args.indices)
        for index, obs, state, previous, noise_key, final, estimates in cases:
            for impulse in args.impulses:
                changed = exp.impulse(state, impulse)
                new_obs = exp.env.get_obs(changed)
                case_seed = (20261130 if trajectory_seed == -1 else trajectory_seed) + index*997
                case = {"trajectory_seed": trajectory_seed, "state_index": index, "timestep": int(state.timestep),
                        "dvx": impulse, "pools": {}, "selections": {}, "scores": {}}
                pool_actions = {"old": final}
                pool_estimates = {"old": estimates}
                if "fresh" in args.pools:
                    a, e = exp.trace(noise_key, new_obs, new_obs, 0)
                    pool_actions["fresh"], pool_estimates["fresh"] = np.asarray(a), np.asarray(e)
                if "refresh" in args.pools:
                    a, e = exp.trace(noise_key, obs, new_obs, 2)
                    pool_actions["refresh"], pool_estimates["refresh"] = np.asarray(a), np.asarray(e)
                if "fresh3" in args.pools:
                    a, e = exp.fresh_three(noise_key, new_obs)
                    pool_actions["fresh3"], pool_estimates["fresh3"] = np.asarray(a), np.asarray(e)
                # No-impulse variants must reduce to the same upstream flow path.
                if impulse == 0:
                    for pool, actions in pool_actions.items():
                        if pool != "fresh3":
                            np.testing.assert_allclose(actions, final, atol=2e-4, rtol=2e-4)
                for pool, actions in pool_actions.items():
                    if pool != "old" and np.array_equal(actions, final):
                        case["pools"][pool] = dict(case["pools"]["old"], reused_identical_actions_from="old")
                    else:
                        case["pools"][pool] = exp.evaluate(changed, actions, case_seed, args.continuation_seeds, args.steps)
                    score = np.asarray(case["pools"][pool]["short_score"])
                    case["selections"][pool+"_full_dynamics"] = {"pool": pool, "index": int(score.argmin())}
                    early_nfe = 3 if pool == "refresh" else 2
                    early_score = exp.score(exp.start(changed, pool_estimates[pool][early_nfe-1]))
                    case["scores"][pool+"_early_dynamics"] = early_score.tolist()
                    case["selections"][pool+f"_early{early_nfe}_dynamics"] = {"pool": pool, "index": int(early_score.argmin())}
                    survivors = np.argsort(early_score)[:2]
                    chosen = int(survivors[np.argmin(score[survivors])])
                    case["selections"][pool+f"_early{early_nfe}_keep2"] = {"pool": pool, "index": chosen}
                old_score = np.asarray(case["pools"]["old"]["short_score"])
                cont = exp.continuity(estimates[1], previous)
                cont_final = exp.continuity(final, previous)
                case["scores"]["continuity_early2"] = cont.tolist()
                case["selections"]["old_early2_continuity"] = {"pool": "old", "index": int(cont.argmin())}
                case["selections"]["old_full_continuity"] = {"pool": "old", "index": int(cont_final.argmin())}
                # Delayed feedback: prune before seeing the impulse, then rescore
                # retained branches with exact post-impulse physics at commit time.
                top2 = np.argsort(cont)[:2]
                case["selections"]["late_feedback_continuity_keep2"] = {"pool": "old", "index": int(top2[np.argmin(old_score[top2])])}
                effective = np.clip(estimates[1], -1, 1).copy()
                effective[..., 4:] = np.clip(effective[..., 4:], 0, 1)
                mask = np.array([0, 0, 0, 0, 1, 1] if args.level == "hard_lunar_lander" else [1, 1, 1, 1, 0, 0])
                effective *= mask
                effective_prev = np.clip(previous, -1, 1).copy()
                effective_prev[..., 4:] = np.clip(effective_prev[..., 4:], 0, 1)
                effective_prev *= mask
                active_cont = exp.continuity(effective, effective_prev)
                case["scores"]["active_continuity_early2"] = active_cont.tolist()
                case["selections"]["old_early2_active_continuity"] = {"pool": "old", "index": int(active_cont.argmin())}
                best = int(cont.argmin())
                distances = np.linalg.norm(effective-effective[best], axis=(1, 2))
                distances[best] = -1
                diverse = np.array([best, int(distances.argmax())])
                case["selections"]["late_feedback_diverse_keep2"] = {"pool": "old", "index": int(diverse[np.argmin(old_score[diverse])])}
                case["summary"] = summarize_case(case)
                result["cases"].append(case)
                (out/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
                rates = {p: (round(v["uniform_success"], 3), v["best_in_pool"]) for p,v in case["summary"]["pools"].items()}
                print(f"trajectory={trajectory_seed} state={index} impulse={impulse:+g}: (random,best)={rates}", flush=True)
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
