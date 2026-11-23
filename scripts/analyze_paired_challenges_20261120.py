"""Source-paired pilot statistics and right-hand-clause inspection."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from evaluate_head_semantics import load_evaluator
from itm.models.mdm_correction import ROOT, read, verify
from run_publication_injection_full_v2 import co_embeddings
from run_publication_test_main import compact
from run_paired_challenges_20261120 import BASE, WORDS

OUT=ROOT/'outputs/itm_rework/analysis/paired-challenges-20261120-v1'


def wrist_path(motion):
    # Right-left shoulder span defines a horizontal actor-relative axis.
    span=motion[:,17]-motion[:,16]
    span[:,1]=0
    length=np.linalg.norm(span,axis=1)
    if np.min(length)<1e-5:
        raise ValueError('Degenerate shoulders')
    side=span/length[:,None]
    hand=motion[:,21]-motion[:,17]
    return np.column_stack(((hand*side).sum(1), hand[:,1]))


def filmstrip(rows, name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sources=list(dict.fromkeys(r['mid'] for r in rows))
    arms=list(dict.fromkeys(r['arm'] for r in rows))
    fig,axes=plt.subplots(len(sources),len(arms),figsize=(2*len(arms),2*len(sources)),sharex=True,sharey=True,squeeze=False)
    for r in rows:
        ax=axes[sources.index(r['mid']),arms.index(r['arm'])]
        m=np.array(read(OUT/r['arm']/(r['task_id']+'.json'))['motion'])
        xy=wrist_path(m)
        ax.plot(xy[:,0],xy[:,1],lw=1,color='#8494a3')
        ax.scatter(xy[:,0],xy[:,1],s=4,c=np.linspace(0,1,len(xy)),cmap='viridis')
        ax.plot(0,0,'+',color='red');ax.set_aspect('equal');ax.set_title(r['mid']+' '+r['arm'],fontsize=8)
        ax.grid(alpha=.2)
    fig.supxlabel('Right wrist relative to right shoulder, lateral displacement (m)')
    fig.supylabel('Vertical displacement (m)')
    fig.tight_layout()
    fig.savefig(OUT/('right-hand-'+name+'.png'),dpi=115)
    plt.close(fig)


def run():
    live=read(OUT/'live.json')
    assert live['status']=='completed' and len(live['rows'])==80
    rows=live['rows']; old=read(BASE)
    evaluator,vectorizer=load_evaluator(old,torch.device('cpu'))
    ds=read(verify(old['dataset']))
    means=[np.load(verify(ds[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    means+=[np.load(verify(old['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
    inputs={t['task_id']:t for t in live['tasks']}
    edits=[r for r in rows if r['group']!='native']
    features=[]; captions=[]
    for r in edits:
        record=read(OUT/r['arm']/(r['task_id']+'.json'))
        with np.load(verify(record['source'])) as z:features.append(z['normalized'].copy())
        tokens=['sos/OTHER']+WORDS.split()+['eos/OTHER']
        captions.append(dict(inputs[r['task_id']],caption_length=len(tokens),tokens=tokens+['unk/OTHER']*(22-len(tokens))))
    class Counter:
        state={'semantic_batches':0}
        def check(self):pass
    text,emb=co_embeddings(evaluator,vectorizer,captions,features,means,Counter())
    for r,score in zip(edits,np.linalg.norm(text-emb,axis=-1)):
        r['metrics']['wave_clause_matching']=float(score)
    groups=defaultdict(list)
    for r in rows:groups[(r['group'],r['arm'])].append(r)
    keys=['head_acceleration_RMSE_m_s2','jerk_absolute_m_s3','matching_score','wave_clause_matching','wrist_speed','wrist_above_elbow','height_contact_horizontal_speed_proxy_m_s','height_contact_coverage']
    summary=[]
    for (group,arm),group_rows in groups.items():
        values={k:[r['metrics'][k] for r in group_rows if r['metrics'].get(k) is not None] for k in keys}
        summary.append(dict(group=group,arm=arm,n=len(group_rows),valid={k:len(v) for k,v in values.items()},means={k:float(np.mean(v)) for k,v in values.items() if v}))
    compact(OUT/'analysis.json',dict(summary=summary,rows=rows,hand_clause='Whole-body retrieval evaluator against the isolated wave clause; human behavior review still required.'))
    for name in ['wave','conflict']:filmstrip([r for r in edits if r['group']==name],name)
    for g in summary:print(g['group'],g['arm'],g['n'],{k:round(v,4) for k,v in g['means'].items()})


if __name__=='__main__':run()
