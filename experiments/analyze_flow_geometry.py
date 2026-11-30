"""Archive the branch-mixture failure and exploratory flow-geometry diagnostics."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from impulse_probe import ROOT


def threshold(train, name, low):
    x=np.array([r['features'][name] for r in train]);y=np.array([r['old_pool_empty'] for r in train],bool)
    s=np.sort(np.unique(x))
    candidates=[s[0]-1e-8,*((s[:-1]+s[1:])/2),s[-1]+1e-8]
    ranked=[]
    for t in candidates:
        p=(x<t) if low else (x>t)
        ba=.5*(p[y].mean()+(~p[~y]).mean())
        ranked.append((ba,-abs(p.mean()-y.mean()),float(t)))
    return max(ranked)[2]


def main():
    val=json.loads((ROOT/'experiments/results/20261201/validation.json').read_text())
    rows=[c for c in val['cases'] if c['dvx']]
    audit=[]
    for c in rows:
        anchor=int(np.argsort(c['scores']['active_continuity_early2'])[0])
        fresh_score=np.array(c['pools']['fresh3']['short_score'])
        old_score=np.array(c['pools']['old']['short_score'])
        mixed=fresh_score.copy();mixed[anchor]=old_score[anchor]
        base=int(fresh_score.argmin());chosen=int(mixed.argmin())
        old=np.array(c['pools']['old']['success']).mean(axis=0)
        fresh=np.array(c['pools']['fresh3']['success']).mean(axis=0)
        rec={'trajectory_seed':c['trajectory_seed'],'state_index':c['state_index'],'dvx':c['dvx'],
             'old_pool_empty':c['summary']['pools']['old']['best_in_pool']==0,
             'anchor_index':anchor,'fresh_selection_index':base,'mixture_selection_index':chosen,
             'mixture_selects_old':bool(chosen==anchor),
             'fresh_selected_success':float(fresh[base]),
             'mixture_selected_success':float(old[anchor] if chosen==anchor else fresh[chosen]),
             'fresh_selected_short_score':float(fresh_score[base]),
             'old_anchor_short_score':float(old_score[anchor]),
             'old_anchor_success':float(old[anchor]),
             'fresh_same_noise_anchor_success':float(fresh[anchor])}
        audit.append(rec)
    geo=json.loads((ROOT/'probe_output/flow_geometry_audit.json').read_text())
    events=[r for r in geo['rows'] if r['dvx']]
    chosen_feature='one_call_jump_mean'
    confusion=np.zeros((2,2),int);folds=[]
    for seed in val['args']['trajectory_seeds']:
        train=[r for r in events if r['trajectory_seed']!=seed]
        test=[r for r in events if r['trajectory_seed']==seed]
        t=threshold(train,chosen_feature,low=True)
        for r in test:
            pred=r['features'][chosen_feature]<t
            confusion[int(r['old_pool_empty']),int(pred)]+=1
        folds.append({'held_out_trajectory_seed':seed,'trained_threshold':t})
    better=[r for r in events if r['refresh_minus_restart_success']>0]
    worse=[r for r in events if r['refresh_minus_restart_success']<0]
    result={'scope':'Retrospective analysis of same 24 validation event cases; all feature choices and polarity are post-hoc. LOTO trains threshold in two trajectories then tests the third, but is not a new dataset.',
            'mixture':{'cases':audit,'n_mixture_selects_old':sum(r['mixture_selects_old'] for r in audit),
                       'n_selection_index_changed':sum(r['fresh_selection_index']!=r['mixture_selection_index'] for r in audit),
                       'net_success_count_change_of_48':int(round(2*sum(r['mixture_selected_success']-r['fresh_selected_success'] for r in audit)))},
            'geometry':{'n_old_pool_empty':sum(r['old_pool_empty'] for r in events),
                        'n_refresh_better_than_restart':len(better),'n_refresh_worse_than_restart':len(worse),
                        'leave_one_trajectory_out_low_jump_threshold':folds,
                        'confusion_TN_FP_FN_TP':confusion.ravel().tolist(),
                        'balanced_accuracy':float(.5*(confusion[0,0]/confusion[0].sum()+confusion[1,1]/confusion[1].sum())),
                        'feature_auc':geo['event_summary']['features'],
                        'refresh_better_cases':[(r['trajectory_seed'],r['state_index'],r['dvx']) for r in better],
                        'refresh_worse_cases':[(r['trajectory_seed'],r['state_index'],r['dvx']) for r in worse]}}
    out=ROOT/'probe_output/flow_geometry_summary.json';out.write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for r in events:
        x=r['features']['one_call_jump_mean'];y=r['features']['updated_branch_spread_after_3']
        color='#d94f45' if r['old_pool_empty'] else '#4a79a8'
        marker='^' if r['refresh_minus_restart_success']>0 else ('v' if r['refresh_minus_restart_success']<0 else 'o')
        axes[0].scatter(x,y,color=color,marker=marker,s=75,edgecolor='white',linewidth=.5)
        if r['old_pool_empty'] or r['refresh_minus_restart_success']:
            axes[0].annotate(f"{str(r['trajectory_seed'])[-2:]}:{r['state_index']}{'+' if r['dvx']>0 else '-'}",(x,y),xytext=(4,4),textcoords='offset points',fontsize=7)
    axes[0].set(xlabel='One-call update jump, active controls',ylabel='Branch disagreement after update',title='Red: old pool has no observed success')
    axes[0].grid(alpha=.2)
    gains=[r for r in audit if r['mixture_selected_success']<r['fresh_selected_success']]
    x=np.arange(len(gains))
    axes[1].bar(x-.18,[r['fresh_selected_success'] for r in gains],width=.36,color='#497bd2',label='3-step restart')
    axes[1].bar(x+.18,[r['mixture_selected_success'] for r in gains],width=.36,color='#ad7061',label='Replace 1 branch with old')
    axes[1].set(xticks=x,xticklabels=[f"{str(r['trajectory_seed'])[-2:]}:{r['state_index']}{'+' if r['dvx']>0 else '-'}" for r in gains],ylim=(0,1.15),ylabel='64-step success across 2 seeds',title='Four harmed conditions, net -6 / 48')
    axes[1].legend(fontsize=8)
    fig.savefig(ROOT/'probe_output/flow_geometry_summary.png',dpi=160);plt.close(fig)
    print(json.dumps({'mixture_net_success_count_change_of_48':result['mixture']['net_success_count_change_of_48'],
                      'geometry':{k:result['geometry'][k] for k in ['n_old_pool_empty','n_refresh_better_than_restart','n_refresh_worse_than_restart','confusion_TN_FP_FN_TP','balanced_accuracy']}},indent=2))


if __name__=='__main__':main()
