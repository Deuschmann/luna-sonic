"""Separate short-value scoring error from early-action error after an impulse.

Forecast rollouts use noise independent of outcome rollouts. Exact physics and
policy continuation are an upper-fidelity diagnostic, not a cheap online method.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import jax
import numpy as np
from impulse_probe import Experiment, ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="probe_output/impulse_pilot/results.json")
    parser.add_argument("--output", default="probe_output/horizon_pilot")
    parser.add_argument("--horizons", nargs="+", type=int, default=[8, 16, 32])
    parser.add_argument("--forecast-seeds", type=int, default=1)
    args = parser.parse_args()
    assert min(args.horizons)>=8 and all((h-8)%4==0 for h in args.horizons)
    source = json.loads((ROOT / args.input).read_text())
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    exp = Experiment(source["args"]["level"])
    result = {"args": vars(args), "source_sha256": hashlib.sha256((ROOT/args.input).read_bytes()).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "parent_commit": subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              "protocol": "Old candidate pool only; compare early-NFE2 actions and final actions under exact forecasts. Forecast and outcome continuation-noise keys are independent. Forecast seeds matched across actions, horizons, and impulse sizes.", "cases": []}
    for trajectory_seed in source["args"]["trajectory_seeds"]:
        states = exp.original_states(source["args"]["indices"]) if trajectory_seed==-1 else exp.new_states(trajectory_seed,source["args"]["indices"])
        for index, obs, state, previous, noise_key, final, estimates in states:
            for original in [c for c in source["cases"] if c["trajectory_seed"]==trajectory_seed and c["state_index"]==index]:
                changed = exp.impulse(state, original["dvx"])
                scores = {stage: {str(h): [] for h in args.horizons}
                          for stage in ["early2","final","early2_terminal","final_terminal"]}
                finite_checks = []
                def record(stage, horizon, carry):
                    scores[stage][str(horizon)].append(exp.score(carry).tolist())
                    # Kinetix takes max reward across physics substeps. A negative
                    # terminal event can therefore have aggregate reward zero.
                    # Account for every non-success terminal, not just reward<0.
                    terminal = np.asarray(carry[1]) & ~np.asarray(carry[3])
                    aware = 1000*terminal - 1000*np.asarray(carry[3],int) + np.asarray(carry[5])
                    scores[stage+"_terminal"][str(horizon)].append(aware.tolist())
                    valid = np.ones(8,bool)
                    for leaf in jax.tree.leaves(carry[0]):
                        valid &= np.isfinite(np.asarray(leaf)).reshape(8,-1).all(axis=1)
                    finite_checks.append(bool(valid.all()))
                for stage, actions in [("early2",estimates[1]),("final",final)]:
                    first = exp.start(changed, actions)
                    if stage=="final":
                        np.testing.assert_allclose(exp.score(first),original["pools"]["old"]["short_score"],atol=2e-4,rtol=2e-4)
                    for seed in range(args.forecast_seeds):
                        carry = first
                        # Deliberately disjoint from impulse_probe's outcome seeds.
                        rng = jax.random.key(77123401 + seed*10007 + index*199 + max(trajectory_seed,0))
                        if 8 in args.horizons:
                            record(stage,8,carry)
                        for t in range(12,max(args.horizons)+1,4):
                            rng, future_key = jax.random.split(rng)
                            carry = exp.advance(carry,exp.continuation(carry[0],future_key))
                            if t in args.horizons:
                                record(stage,t,carry)
                actual = np.mean(original["pools"]["old"]["success"],axis=0)
                chosen, success = {}, {}
                for h in args.horizons:
                    early = np.mean(scores["early2"][str(h)],axis=0)
                    full = np.mean(scores["final"][str(h)],axis=0)
                    early_idx, full_idx = int(early.argmin()), int(full.argmin())
                    keep2 = np.argsort(early)[:2]
                    chosen[f"early2_h{h}"]=early_idx
                    chosen[f"final_h{h}"]=full_idx
                    chosen[f"early2_keep2_h{h}"]=int(keep2[np.argmin(full[keep2])])
                    for label in [f"early2_h{h}",f"final_h{h}",f"early2_keep2_h{h}"]:
                        success[label]=float(actual[chosen[label]])
                    aware_early = np.mean(scores["early2_terminal"][str(h)],axis=0)
                    aware_full = np.mean(scores["final_terminal"][str(h)],axis=0)
                    survivors = np.argsort(aware_early)[:2]
                    chosen[f"terminal_early2_h{h}"] = int(aware_early.argmin())
                    chosen[f"terminal_final_h{h}"] = int(aware_full.argmin())
                    chosen[f"terminal_keep2_h{h}"] = int(survivors[np.argmin(aware_full[survivors])])
                    for label in [f"terminal_early2_h{h}",f"terminal_final_h{h}",f"terminal_keep2_h{h}"]:
                        success[label]=float(actual[chosen[label]])
                case={"trajectory_seed":trajectory_seed,"state_index":index,"dvx":original["dvx"],
                      "scores":scores,"chosen":chosen,"success":success,
                      "old_pool_success_by_seed":original["pools"]["old"]["success"],
                      "pool_best":float(actual.max()),"uniform_success":float(actual.mean()),
                      "all_forecast_states_finite":all(finite_checks)}
                result["cases"].append(case)
                (output/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False))
                print(f"trajectory={trajectory_seed} state={index} impulse={original['dvx']:+g}: {success}",flush=True)
    print(f"Saved {output}",flush=True)


if __name__=="__main__":
    main()
