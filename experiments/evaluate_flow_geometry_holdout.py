"""Score precommitted geometry risk detector on unseen trajectory seeds."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
THRESHOLD=0.583028107881546


def main():
    source=ROOT/'probe_output/geometry_holdout/results.json'
    geometry=ROOT/'probe_output/geometry_holdout/flow_geometry.json'
    outcomes=json.loads(source.read_text())
    features=json.loads(geometry.read_text())
    cases=outcomes['cases']
    rows=[r for r in features['rows'] if r['dvx']]
    assert len(cases)==len(rows)==24
    assert {c['trajectory_seed'] for c in cases}=={20261204,20261205,20261206}
    cm=np.zeros((2,2),int)
    contrasts={'refresh_better':0,'refresh_worse':0,'tie':0}
    details=[]
    for r in rows:
        empty=bool(r['old_pool_empty'])
        pred=r['features']['one_call_jump_mean']<THRESHOLD
        cm[int(empty),int(pred)]+=1
        delta=r['refresh_minus_restart_success']
        contrasts['refresh_better' if delta>0 else ('refresh_worse' if delta<0 else 'tie')]+=1
        details.append({'trajectory_seed':r['trajectory_seed'],'state_index':r['state_index'],'dvx':r['dvx'],
                        'empty':empty,'predicted_empty':bool(pred),'one_call_jump_mean':r['features']['one_call_jump_mean'],
                        'updated_branch_spread_after_3':r['features']['updated_branch_spread_after_3'],
                        'refresh_minus_restart_success':delta})
    tn,fp,fn,tp=cm.ravel()
    result={'protocol':'Predictions fixed in experiments/results/20261201/GEOMETRY_HOLDOUT_PROTOCOL.md before these seeds were run.',
            'threshold':THRESHOLD,'confusion_TN_FP_FN_TP':[int(tn),int(fp),int(fn),int(tp)],
            'sensitivity':None if not tp+fn else float(tp/(tp+fn)),
            'specificity':None if not tn+fp else float(tn/(tn+fp)),
            'precision':None if not tp+fp else float(tp/(tp+fp)),
            'refresh_vs_restart':contrasts,'cases':details}
    dest=ROOT/'probe_output/geometry_holdout/evaluation.json'
    dest.write_text(json.dumps(result,indent=2))
    train=json.loads((ROOT/'experiments/results/20261201/flow_geometry_audit.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True,constrained_layout=True)
    for ax,part,title in [(axes[0],[r for r in train['rows'] if r['dvx']],'Exploratory: 6 / 24 empty'),
                          (axes[1],rows,'New holdout: 1 / 24 empty')]:
        for r in part:
            ax.scatter(r['features']['one_call_jump_mean'],0.5 if r['old_pool_empty'] else 0,
                       color='#d94f45' if r['old_pool_empty'] else '#4a79a8',s=55,alpha=.8)
        ax.axvline(THRESHOLD,color='#222',linestyle='--',linewidth=1,label='Fixed threshold')
        ax.set(title=title,xlabel='One-call geometry jump',yticks=[0,.5],yticklabels=['Old pool not empty','Old pool empty'],ylim=(-.2,.7))
        ax.grid(alpha=.15)
    axes[1].legend(fontsize=8)
    fig.savefig(ROOT/'probe_output/geometry_holdout/risk_holdout.png',dpi=160)
    plt.close(fig)
    print(json.dumps({k:result[k] for k in ['confusion_TN_FP_FN_TP','sensitivity','specificity','precision','refresh_vs_restart']},indent=2))


if __name__=='__main__':main()
