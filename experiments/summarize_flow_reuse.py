"""Aggregate fixed-grid reuse experiments with paired case comparisons."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT/'probe_output'/name).read_text())['cases']


def mean(c,m):return float(np.mean(c['results'][m]['success']))


def summarize(cases,methods):
    if not cases:return None
    out={'conditions':len(cases),'executions_per_method':2*len(cases),
         'success_count':{m:sum(sum(c['results'][m]['success']) for c in cases) for m in methods},
         'pairwise':{}}
    if cases[0]['d']:
        out['boundary_jump_mean']={m:float(np.mean([c['results'][m]['boundary_jump'] for c in cases])) for m in methods}
    for m in methods:
        if m=='cold':continue
        diffs=[mean(c,m)-mean(c,'cold') for c in cases]
        out['pairwise'][m+'_vs_cold']={'win':sum(x>0 for x in diffs),'loss':sum(x<0 for x in diffs),'tie':sum(x==0 for x in diffs)}
    return out


def main():
    one_old=[c for c in json.loads((ROOT/'experiments/results/20261201/first_feedback.json').read_text())['cases'] if c['dvx']]
    one_new=json.loads((ROOT/'probe_output/one_call_holdout.json').read_text())['cases']
    def one_value(c,m):
        x=c['methods'][m]['success']
        return float(np.mean(x)) if isinstance(x,list) else float(x)
    one_call={}
    one_methods=['refresh_one_new_call','fresh3_one_new_call','fresh_one_new_call']
    for label,part in [('discovery',one_old),('holdout',one_new),('combined',one_old+one_new)]:
        one_call[label]={'conditions':len(part),'success_count':{m:int(round(2*sum(one_value(c,m) for c in part))) for m in one_methods},
                         'refresh_pairwise':{m:{'win':sum(one_value(c,one_methods[0])>one_value(c,m) for c in part),
                                                'loss':sum(one_value(c,one_methods[0])<one_value(c,m) for c in part),
                                                'tie':sum(one_value(c,one_methods[0])==one_value(c,m) for c in part)} for m in one_methods[1:]}}
    sets={'tight_discovery':load('boundary_tight_discovery.json'),
          'tight_holdout':load('boundary_tight_holdout.json'),
          'prefix_discovery':load('boundary_prefix_discovery.json'),
          'prefix_holdout':load('boundary_prefix_holdout.json')}
    assert len(sets['tight_discovery'])==len(sets['tight_holdout'])==144
    assert len(sets['prefix_discovery'])==len(sets['prefix_holdout'])==96
    result={'one_call':one_call}
    for name,cases in sets.items():
        methods=['cold','refresh','rewind']+(['rtc'] if name.startswith('prefix') else [])
        axes=({'t':[.6,.8],'dvx':[-4.,-2.,-.5,.5,2.,4.]}
              if name.startswith('tight') else {'d':[1,2],'dvx':[-4.,-2.,2.,4.]})
        axis=list(axes)[0]
        result[name]={'overall':summarize(cases,methods),
                      'poststate_overall':summarize([c for c in cases if c['state_index']>0],methods),
                      'by_cell':{f'{v:g}_{dvx:+g}':summarize([c for c in cases if abs(c[axis]-v)<1e-5 and c['dvx']==dvx],methods)
                                 for v in axes[axis] for dvx in axes['dvx']},
                      'poststate_by_cell':{f'{v:g}_{dvx:+g}':summarize([c for c in cases if c['state_index']>0 and abs(c[axis]-v)<1e-5 and c['dvx']==dvx],methods)
                                           for v in axes[axis] for dvx in axes['dvx']},
                      'by_magnitude':{f'{v:g}_{mag:g}':summarize([c for c in cases if abs(c[axis]-v)<1e-5 and abs(c['dvx'])==mag],methods)
                                      for v in axes[axis] for mag in sorted({abs(x) for x in axes['dvx']})}}
    out=ROOT/'probe_output/flow_reuse_summary.json';out.write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    for row,mode in enumerate(['tight','prefix']):
        for col,phase in enumerate(['discovery','holdout']):
            key=mode+'_'+phase
            axis_values=[.6,.8] if mode=='tight' else [1,2]
            impulses=[-4.,-2.,-.5,.5,2.,4.] if mode=='tight' else [-4.,-2.,2.,4.]
            mat=np.array([[result[key]['by_cell'][f'{v:g}_{dvx:+g}']['success_count']['refresh']-
                            result[key]['by_cell'][f'{v:g}_{dvx:+g}']['success_count']['cold']
                            for dvx in impulses] for v in axis_values])
            ax=axes[row,col];ax.imshow(mat,cmap='RdBu',vmin=-12,vmax=12,aspect='auto')
            for i in range(2):
                for j in range(len(impulses)):ax.text(j,i,str(mat[i,j]),ha='center',va='center',fontsize=10)
            ax.set(xticks=range(len(impulses)),xticklabels=[f'{x:+g}' for x in impulses],
                   yticks=[0,1],yticklabels=[str(v) for v in axis_values],
                   xlabel='Velocity impulse (m/s)',ylabel='Feedback τ' if mode=='tight' else 'Fixed prefix d',
                   title=f'{mode}: {phase} | refresh minus cold successes / 24')
    fig.savefig(ROOT/'probe_output/flow_reuse_boundary.png',dpi=160);plt.close(fig)
    print(json.dumps({k:v['overall'] for k,v in result.items() if k!='one_call'},indent=2))


if __name__=='__main__':main()
