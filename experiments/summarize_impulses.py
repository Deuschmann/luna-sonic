"""Build auditable summaries and figures from every discovery/validation case."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from impulse_probe import ROOT


def mean(xs):return float(np.mean(xs))


def aggregate(cases):
    return {'cases':len(cases),
        'methods':{m:mean([c['summary']['methods'][m] for c in cases]) for m in cases[0]['summary']['methods']},
        'pools':{p:{k:mean([c['summary']['pools'][p][k] for c in cases])
                    for k in ['uniform_success','best_in_pool','mixed','all_failed_to_succeed']}
                 for p in cases[0]['pools']}}


def main():
    pilot=json.loads((ROOT/'probe_output/impulse_pilot/results.json').read_text())
    val=json.loads((ROOT/'probe_output/impulse_validation/results.json').read_text())
    events=[c for c in val['cases'] if c['dvx']]
    controls=[c for c in val['cases'] if not c['dvx']]
    assert len(pilot['cases'])==36 and len(events)==24 and len(controls)==12
    hp=json.loads((ROOT/'probe_output/horizon_pilot/results.json').read_text())['cases']
    hp=[c for c in hp if c['dvx']]
    hv=[]
    for seed in [20261201,20261202,20261203]:
        data=json.loads((ROOT/f'probe_output/horizon_validation_{seed}/results.json').read_text())
        assert len(data['cases'])==12 and all(c['all_forecast_states_finite'] for c in data['cases'])
        hv += [c for c in data['cases'] if c['dvx']]
    first=json.loads((ROOT/'probe_output/first_feedback.json').read_text())['cases']
    assert len(first)==36
    first=[c for c in first if c['dvx']]
    timing=json.loads((ROOT/'probe_output/feedback_timing.json').read_text())
    result={'design':{'discovery_cases':36,'validation_event_cases':24,'validation_controls':12,
                     'independent_validation_trajectory_seeds':3,'candidates_per_pool':8,'outcome_seeds':2,
                     'forecast_seeds_validation':2,'outcome_horizon':64,'impulses_m_per_s':[-2,2]},
            'event':aggregate(events),'control':aggregate(controls),
            'by_trajectory':{str(s):aggregate([c for c in events if c['trajectory_seed']==s]) for s in [20261201,20261202,20261203]},
            'horizon_discovery':{k:mean([c['success'][k] for c in hp]) for k in hp[0]['success']},
            'horizon_validation':{k:mean([c['success'][k] for c in hv]) for k in hv[0]['success']},
            'one_new_velocity_call':{k:mean([c['methods'][k]['success'] for c in first]) for k in first[0]['methods']},
            'feedback_timing_ms':{k:v['median_ms'] for k,v in timing['timing'].items()},
            'old_pool_empty_count':sum(c['summary']['pools']['old']['best_in_pool']==0 for c in events),
            'old_pool_empty_recovered':{p:sum(c['summary']['pools']['old']['best_in_pool']==0 and c['summary']['pools'][p]['best_in_pool']>0 for c in events) for p in ['fresh','refresh','fresh3']},
            'new_pool_support_regressions':{p:sum(c['summary']['pools'][p]['best_in_pool']<c['summary']['pools']['old']['best_in_pool'] for c in events) for p in ['fresh','refresh','fresh3']}}
    for k in [1,2]:
        result[f'pre_feedback_continuity_keep{k}_pool_upper']=mean([
            np.mean(c['pools']['old']['success'],axis=0)[np.argsort(c['scores']['continuity_early2'])[:k]].max() for c in events])
    # Exploratory branch-mixture audit. No future outcome is used to choose anchors.
    mixtures={}
    for keep in [0,1,2,4,8]:
        values=[]
        for c in events:
            anchors=np.argsort(c['scores']['active_continuity_early2'])[:keep]
            score=np.array(c['pools']['fresh3']['short_score']);success=np.array(c['pools']['fresh3']['success'],float)
            score[anchors]=np.array(c['pools']['old']['short_score'])[anchors]
            success[:,anchors]=np.array(c['pools']['old']['success'])[:,anchors]
            values.append(success.mean(0)[score.argmin()])
        mixtures[str(keep)]=mean(values)
    result['exploratory_old_anchor_mixture_selected_success']=mixtures
    out=ROOT/'probe_output/impulse_summary';out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(result,indent=2))

    fig,axes=plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
    impulses=pilot['args']['impulses'];indices=pilot['args']['indices']
    grid=np.array([[next(c['summary']['pools']['old']['uniform_success'] for c in pilot['cases'] if c['state_index']==i and c['dvx']==v) for v in impulses] for i in indices])
    axes[0,0].imshow(grid,vmin=0,vmax=1,cmap='RdYlGn',aspect='auto')
    for i in range(len(indices)):
        for j in range(len(impulses)):axes[0,0].text(j,i,f'{grid[i,j]:.2f}',ha='center',va='center',fontsize=9)
    axes[0,0].set(xticks=range(len(impulses)),xticklabels=impulses,yticks=range(len(indices)),yticklabels=indices,
                  xlabel='Horizontal velocity impulse (m/s)',ylabel='Discovery state index',title='Discovery: candidate outcomes now differ')
    pools=['old','refresh','fresh3','fresh'];labels=['Old\n5 steps','Refresh\n2 old + 3 new','Restart\n3 new','Restart\n5 new']
    actual=[result['event']['methods'][p+'_full_dynamics'] for p in pools]
    upper=[result['event']['pools'][p]['best_in_pool'] for p in pools]
    x=np.arange(4)
    axes[0,1].bar(x,upper,color='#dfe7ef',label='Retrospective pool upper bound')
    axes[0,1].bar(x,actual,color=['#7a8999','#159c8b','#497bd2','#8e64b4'],label='Selected using 8-step physics')
    for i,a in enumerate(actual):axes[0,1].text(i,a+.012,f'{a:.1%}',ha='center',fontsize=10)
    axes[0,1].set(xticks=x,xticklabels=labels,ylim=(0,1.13),ylabel='Success within 64 steps',title='New trajectories: changing the candidate pool helps')
    axes[0,1].legend(fontsize=8,loc='upper left')
    dx=np.arange(2)
    discovery=[result['horizon_discovery'][f'final_h{h}'] for h in [8,32]]
    validation=[result['horizon_validation'][f'final_h{h}'] for h in [8,32]]
    axes[1,0].bar(dx-.18,discovery,width=.36,label='Discovery',color='#adbecf')
    axes[1,0].bar(dx+.18,validation,width=.36,label='New trajectories',color='#476687')
    axes[1,0].set(xticks=dx,xticklabels=['8-step forecast','32-step forecast'],ylim=(0,1),ylabel='Selected success',title='Longer forecasting alone did not transfer')
    axes[1,0].legend()
    tkeys=['refresh_remaining3_N8','restart3_N8','restart5_N8']
    tv=[result['feedback_timing_ms'][k] for k in tkeys]
    axes[1,1].barh(range(3),tv,color=['#159c8b','#497bd2','#8e64b4'])
    for i,v in enumerate(tv):axes[1,1].text(v+.025,i,f'{v:.3f} ms',va='center')
    axes[1,1].set(yticks=range(3),yticklabels=['Refresh: 3 calls','Restart: 3 calls','Restart: 5 calls'],xlim=(0,max(tv)*1.3),
                  xlabel='Post-feedback expert time; scorer/encoding excluded',title='One RTX 5060 Ti, FP32, N=8')
    for ax in [axes[0,1],axes[1,0]]:ax.grid(axis='y',alpha=.2)
    fig.suptitle('Controlled state changes: use new information to generate, then select\n24 event cases + 12 controls; 3 new trajectories; paired continuation seeds',fontsize=14)
    fig.savefig(out/'impulse_results.png',dpi=160);plt.close(fig)
    print(json.dumps({'event_methods':result['event']['methods'],'coverage_recovered':result['old_pool_empty_recovered'],
                      'first_new_call':result['one_new_velocity_call'],'mixtures':mixtures},indent=2))


if __name__=='__main__':main()
