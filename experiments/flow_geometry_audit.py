"""Post-hoc geometry audit of stale candidate pools and condition refresh.

All candidate features are computed before seeing 64-step outcomes. Labels are
read from the archived validation, so every association is exploratory.
"""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from impulse_probe import Experiment, ROOT


def effective(actions):
    """Only the two active lander controls, after environment action clipping."""
    return np.clip(np.asarray(actions)[..., 4:6], 0, 1)


def spread(actions):
    x = effective(actions).reshape(8, -1)
    d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    return float(d[np.triu_indices(8, 1)].mean())


def auc(values, labels):
    values = np.asarray(values)
    labels = np.asarray(labels, bool)
    if labels.sum() == 0 or (~labels).sum() == 0:
        return None
    wins = (values[labels, None] > values[None, ~labels]).sum()
    ties = (values[labels, None] == values[None, ~labels]).sum()
    return float((wins + .5*ties)/(labels.sum()*(~labels).sum()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',default='experiments/results/20261201/validation.json')
    parser.add_argument('--output',default='probe_output/flow_geometry_audit.json')
    args=parser.parse_args()
    source=ROOT/args.source
    original = json.loads(source.read_text())
    lookup = {(c['trajectory_seed'], c['state_index'], c['dvx']):c for c in original['cases']}
    exp = Experiment()
    rows = []
    for seed in original['args']['trajectory_seeds']:
        for index, old_obs, state, _, key, old_final, old_est in exp.new_states(seed, original['args']['indices']):
            for dvx in original['args']['impulses']:
                c = lookup[(seed,index,dvx)]
                changed = exp.impulse(state, dvx)
                new_obs = exp.env.get_obs(changed)
                refresh_final, refresh_est = exp.trace(key, old_obs, new_obs, 2)
                restart_final, restart_est = exp.fresh_three(key, new_obs)
                old_final, old_est = np.asarray(old_final), np.asarray(old_est)
                refresh_final, refresh_est = np.asarray(refresh_final), np.asarray(refresh_est)
                restart_final, restart_est = np.asarray(restart_final), np.asarray(restart_est)
                # Both third calls start from exactly the same old latent at tau=.4.
                # Their endpoint-estimate difference is .6*(v_new-v_old).
                update = effective(refresh_est[2]) - effective(old_est[2])
                jump = np.linalg.norm(update.reshape(8,-1), axis=1)
                raw_update = refresh_est[2][...,4:6] - old_est[2][...,4:6]
                raw_jump = np.linalg.norm(raw_update.reshape(8,-1), axis=1)
                old_spread = spread(old_est[2])
                new_spread = spread(refresh_est[2])
                # First new call in a restart also has a terminal estimate.
                restart_spread = spread(restart_est[0])
                old_x = effective(old_est[2]).reshape(8,-1)
                new_x = effective(refresh_est[2]).reshape(8,-1)
                nearest_new_to_old = float(np.linalg.norm(new_x[:,None]-old_x[None,:],axis=-1).min(axis=1).mean())
                np.testing.assert_allclose(exp.score(exp.start(changed,refresh_final)),c['pools']['refresh']['short_score'],atol=2e-4,rtol=2e-4)
                np.testing.assert_allclose(exp.score(exp.start(changed,restart_final)),c['pools']['fresh3']['short_score'],atol=2e-4,rtol=2e-4)
                r = c['summary']['methods']['refresh_full_dynamics']
                f = c['summary']['methods']['fresh3_full_dynamics']
                row = {'trajectory_seed':seed,'state_index':index,'dvx':dvx,
                       'old_pool_empty':c['summary']['pools']['old']['best_in_pool']==0,
                       'refresh_minus_restart_success':r-f,
                       'features':{'one_call_jump_mean':float(jump.mean()),
                                   'one_call_jump_max':float(jump.max()),
                                   'raw_active_one_call_jump_mean':float(raw_jump.mean()),
                                   'old_control_saturation_fraction':float(np.mean((old_est[2][...,4:6]<=0)|(old_est[2][...,4:6]>=1))),
                                   'updated_control_saturation_fraction':float(np.mean((refresh_est[2][...,4:6]<=0)|(refresh_est[2][...,4:6]>=1))),
                                   'one_call_jump_over_old_spread':float(jump.mean()/(old_spread+1e-6)),
                                   'old_branch_spread_after_3':old_spread,
                                   'updated_branch_spread_after_3':new_spread,
                                   'spread_change':new_spread-old_spread,
                                   'restart_branch_spread_after_1':restart_spread,
                                   'updated_to_old_nearest_distance':nearest_new_to_old,
                                   'old_new_final_shift':float(np.linalg.norm((effective(refresh_final)-effective(old_final)).reshape(8,-1),axis=1).mean())}}
                rows.append(row)
                print(seed,index,dvx,'empty=',row['old_pool_empty'],'jump=',round(row['features']['one_call_jump_mean'],3),flush=True)
    events = [x for x in rows if x['dvx']]
    empties = [bool(x['old_pool_empty']) for x in events]
    advantage = [x['refresh_minus_restart_success']>0 for x in events]
    results = {'protocol':'Post-hoc geometry audit. Active lander controls 4,5 clipped to [0,1]. Third-call condition-jump compares same latent and tau; no outcome used in features. Outcomes were used to choose audit targets, so no independent confirmation.',
               'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
               'rows':rows,
               'event_summary':{'n':len(events),'old_pool_empty_n':sum(empties),
                                'refresh_better_than_restart_n':sum(advantage),
                                'refresh_worse_than_restart_n':sum(x['refresh_minus_restart_success']<0 for x in events),
                                'features':{name:{'empty_auc':auc([x['features'][name] for x in events],empties),
                                                  'refresh_better_auc':auc([x['features'][name] for x in events],advantage),
                                                  'empty_mean':float(np.mean([x['features'][name] for x in events if x['old_pool_empty']])),
                                                  'nonempty_mean':float(np.mean([x['features'][name] for x in events if not x['old_pool_empty']]))}
                                            for name in rows[0]['features']}}}
    out=ROOT/args.output
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(results,indent=2))
    print('Saved',out,flush=True)


if __name__=='__main__':main()
