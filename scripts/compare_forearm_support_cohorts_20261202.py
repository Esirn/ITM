"""Summarize and plot the conditional routing effect on the two separate source cohorts."""
import argparse
from pathlib import Path
from time import sleep

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import repeat_forearm_support_draw_20261202 as study
from run_arm_text_probe_20261201 import artifact,compact,read,verify

OUT=study.OUT
FIELDS=('both_repeat','mean_side_rmse','jerk')


def estimate(values,choices):
    values=np.asarray(values)
    weights=np.eye(3)[choices]
    selected=(values*weights[:,:,None]).sum(axis=1)
    def delta(indices):
        sub=values[indices].mean(axis=1)
        expected=(weights[indices].mean(axis=1)[:,:,None]*sub).sum(axis=1)
        return selected[indices].mean(axis=1)-expected
    return delta


def collect():
    plan=read(OUT/'plan.json');pooled=read(OUT/'pooled.json');probe=read(verify(plan['support']))
    rows=read(verify(probe['validation']));archive=read(study.first.priority.OUT/'plan.json')
    ids=archive['ids'];val={r['mid']:r for r in rows};names=list(study.first.MODES)
    pilot=[val[i]['archive']['repeat'] for i in ids]
    past=np.array([p['outcomes'] for p in pilot]);pc=[names.index(p['mode']) for p in pilot]
    assert len(set(ids).intersection(plan['ids']))==0
    cases=[];choices=[]
    for mid in plan['ids']:
        draws=[read(root/'records'/(mid+'.json')) for root in (study.first.OUT,OUT)]
        cases.append([[[r['metrics'][m][k] for k in FIELDS] for m in names] for r in draws])
        choices.append(names.index(plan['choices'][mid]))
    actual=np.array(cases).mean(axis=1)
    estimators=[estimate(past,pc),estimate(actual,choices)]
    observed=[fn(np.arange(n)[None,:])[0] for fn,n in zip(estimators,[32,29])]
    pilot_effect=probe['policy']['repeat']['difference']['same_dose_mix']
    ref32=[pilot_effect[k]['mean'] for k in ('behavior','rmse','jerk')]
    ref29=[pooled['effects']['same_dose_mix'][k]['mean'] for k in FIELDS]
    np.testing.assert_allclose(observed,[ref32,ref29],atol=1e-10)
    rng=np.random.default_rng(20261202)
    bs=[fn(rng.integers(n,size=(5000,n))) for fn,n in zip(estimators,[32,29])]
    delta=observed[1]-observed[0];versus=bs[1]-bs[0]
    diff={f:study.first.support.stats_ci(delta[i],versus[:,i]) for i,f in enumerate(FIELDS)}
    pilot_metrics=dict(zip(FIELDS,(pilot_effect[k] for k in ('behavior','rmse','jerk'))))
    entries=[('Earlier 32 sources, 2 draws',pilot_metrics),('New 29 sources, 2 draws',pooled['effects']['same_dose_mix'])]
    entries.extend((f'New 29, draw {seed}',e) for seed,e in pooled['per_draw'].items())
    return entries,diff


def run():
    entries,diff=collect()
    specs=[('Repetition rate','Percentage points',100),('Forearm acceleration RMSE','m/s²',1),('Whole-body jerk','m/s³',1)]
    fig,axes=plt.subplots(1,3,figsize=(11,3.1),sharey=True)
    fig.subplots_adjust(left=.22,right=.98,top=.78,bottom=.22,wspace=.35)
    fig.suptitle('IMU-based dose selection minus source-independent assignment',fontsize=13,weight='bold',x=.51)
    for ax,k,(title,unit,scale) in zip(axes,FIELDS,specs):
        ax.axvline(0,color='#7e8790',lw=1,ls='--')
        for i,(_,row) in enumerate(entries):
            v=row[k];value=scale*v['mean'];lower,upper=scale*np.array(v['ci95'])
            color=('#415e80','#9d4b23','#868f96','#868f96')[i]
            ax.errorbar(value,3-i,xerr=[[value-lower],[upper-value]],color=color,capsize=3,lw=1.6,
                        marker='o' if i<2 else 's',ms=6 if i<2 else 4)
        ax.set_title(title,fontsize=10);ax.set_xlabel(unit);ax.set_ylim(-.45,3.45)
        ax.set_yticks([3,2,1,0],labels=[label for label,_ in entries]);ax.grid(axis='x',alpha=.18)
        ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    fig.text(.22,.025,'Points are paired mean differences. Bars are 95% source-bootstrap intervals. Individual draws share the same 29 sources.',fontsize=8)
    path=OUT/'cohort_effects.png';fig.savefig(path,dpi=180,facecolor='white');plt.close(fig)
    compact(OUT/'cohort_comparison.json',dict(new_minus_earlier=diff,estimand='difference of conditional-routing effects vs same-frequency independent assignment; independently resample sources within each cohort. Exploratory across cohorts and draw sets.',
            figure=artifact(path),program=artifact(Path(__file__)),pooled=artifact(OUT/'pooled.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true')
    if p.parse_args().wait:
        while not (OUT/'audit.json').is_file():
            for root in (OUT,study.first.OUT):
                card=read(root/'progress.json')
                if card['status']=='stopped':raise RuntimeError(card['error'])
            sleep(4)
    run()
