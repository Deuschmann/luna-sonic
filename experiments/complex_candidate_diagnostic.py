"""Inspect all candidate outcomes at a prespecified contact-task boundary."""
import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from flow_reuse_boundary import sampler
from impulse_probe import Experiment, ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, required=True)
    ap.add_argument('--prefix', type=int, default=0)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    assert 0 <= args.prefix <= 2
    exp = Experiment('catcher_v3')
    sample = sampler(exp)
    dims = jnp.asarray(exp.action_dims)

    @jax.jit
    def consistency(key, obs, final):
        z = jax.random.normal(key, (8, 8, 6))
        x = (final + z) / 2
        v = exp.policy(jnp.repeat(obs[None], 8, axis=0), x, jnp.asarray(.5, dtype=jnp.float32))
        residual = jnp.take(v - (final - z), dims, axis=-1)
        return jnp.mean(jnp.square(residual), axis=(1, 2))

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {'args': vars(args), 'active_action_dims': exp.action_dims,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'protocol': 'experiments/results/20261201/COMPLEX_ACTION_PROTOCOL.md', 'cases': []}
    for seed in args.seeds:
        for index, obs, state, _, key, old_final, _ in exp.new_states(seed, [12]):
            changed = exp.impulse(state, -4.)
            new_obs = exp.env.get_obs(changed)
            case = {'seed': seed, 'index': index, 'pools': {}}
            for kind in ('cold', 'refresh', 'rewind', 'cold5'):
                if kind == 'cold5':
                    final = np.asarray(exp.trace(key, new_obs, new_obs, 0)[0]).copy()
                else:
                    final = np.asarray(sample(key, obs, new_obs, 3, kind)[0]).copy()
                if args.prefix:
                    final[:, :args.prefix] = np.asarray(old_final[0, :args.prefix])[None]
                outcome = exp.evaluate(changed, final, seed + index * 997, 2, 128)
                success = np.asarray(outcome['success'], dtype=int)
                physical = np.asarray(outcome['short_score'])
                residual = np.asarray(consistency(key, new_obs, jnp.asarray(final)))
                case['pools'][kind] = {'success': success.tolist(), 'short_score': physical.tolist(),
                                       'flow_residual': residual.tolist(),
                                       'physical_pick': int(physical.argmin()),
                                       'flow_pick': int(residual.argmin())}
            result['cases'].append(case)
            out.write_text(json.dumps(result, indent=2, allow_nan=False))
            print(seed, {kind: {'best': np.asarray(p['success']).mean(axis=0).max(),
                                'physical': np.asarray(p['success'])[:, p['physical_pick']].sum(),
                                'flow': np.asarray(p['success'])[:, p['flow_pick']].sum()}
                         for kind, p in case['pools'].items()}, flush=True)
    print('Saved', out, flush=True)


if __name__ == '__main__':
    main()
