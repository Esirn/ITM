"""Test whether the repeat detector benefits from spectral bands beyond motion amount."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import probe_forearm_support_20261202 as parent
from run_arm_text_probe_20261201 import artifact,compact,read,verify

OUT=parent.OUT.parent/'arm-repeat-features-20261202-v1'


def prepare():
    plan=dict(parent=artifact(parent.OUT/'summary.json'),dataset=read(parent.OUT/'plan.json')['dataset'],
              implementation=artifact(Path(__file__)),feature_extractor=artifact(Path(parent.__file__)),
              frozen_parent_model=artifact(parent.OUT/'models.json'),target='repeat',
              comparison='Primary: full minus band-drop AP on the same 157 validation sources. Same train-only scaling and C=1. Paired source bootstrap stratified on val labels, 5000 resamples.',
              controls=['Duration and bilateral acceleration-vector RMS','Duration and distribution summaries (including angular-speed distribution) with six sets of four spectral features removed','Full original predictor, replay archived scores'],
              interpretation='After reading the full-model results. Binary source-geometry classification; not event timing, number-of-cycles estimation, or user intent.')
    path=OUT/'plan.json'
    if path.exists() and read(path)!=plan:raise ValueError('Different feature comparison')
    compact(path,plan)


def distributions(acc,rot,t):
    feats=[np.log(t[-1]-t[0])]
    for side in (0,1):
        for series in (np.linalg.norm(acc[:,side],axis=-1),acc[:,side,1]):
            feats.extend(parent.stats(series))
    for side in (0,1):
        r=rot[:,side]
        for v in r[:,1,:].T:feats.extend(parent.stats(v))
        cosine=(np.einsum('tij,tij->t',r[:-1],r[1:])-1)/2
        feats.extend(parent.stats(np.arccos(np.clip(cosine,-1,1))/np.diff(t)))
    return feats


def run():
    plan=read(OUT/'plan.json')
    for v in ('implementation','parent','feature_extractor','frozen_parent_model'):verify(plan[v])
    parent_summary=read(verify(plan['parent']))
    stored={v['mid']:v for v in read(verify(parent_summary['validation']))}
    dataset=read(verify(plan['dataset']))
    arrays={split:[] for split in ('train','val')}
    for row in dataset['records']:
        with np.load(verify(row['input'])) as z:
            acc=z['acceleration'][:,:2].astype(float);rot=z['orientation'][:,:2].astype(float);t=z['timestamps'].astype(float)
            full=parent.sensor_features(acc,rot,t)['combined']
            no_band=distributions(acc,rot,t)
            energy=[np.log(t[-1]-t[0]),*np.sqrt(np.mean(np.square(acc).sum(-1),axis=0))]
            y=int(parent.priority.metrics.behavioral(z['gt'])['both_repeat'])
        # Full feature layout is 4 x (5 distribution + 4 band), followed by 2 x (15 projections + 5 distribution + 4 band).
        mask=[0]+[1+i*9+j for i in range(4) for j in range(5)]+[37+24*i+j for i in range(2) for j in range(20)]
        np.testing.assert_allclose(no_band,np.array(full)[mask],atol=1e-12)
        arrays[row['split']].append((row['motion_id'],y,energy,no_band,full))
    ids=[r[0] for r in arrays['val']];yv=np.array([r[1] for r in arrays['val']]);yt=np.array([r[1] for r in arrays['train']])
    assert (len(yv),len(yt),yv.sum(),yt.sum())==(157,1280,53,505)
    prob={};scores={}
    for i,label in enumerate(('energy','no_band','full'),2):
        tx=np.array([r[i] for r in arrays['train']]);vx=np.array([r[i] for r in arrays['val']])
        scaler=StandardScaler().fit(tx)
        model=LogisticRegression(C=1.,solver='lbfgs',tol=1e-8,max_iter=2000).fit(scaler.transform(tx),yt)
        prob[label]=model.predict_proba(scaler.transform(vx))[:,1]
        scores[label]=dict(features=tx.shape[1],**parent.scoring(yv,prob[label]))
    np.testing.assert_allclose(prob['full'],[stored[mid]['scores']['repeat'] for mid in ids],rtol=1e-9,atol=1e-9)
    pos=np.flatnonzero(yv);neg=np.flatnonzero(1-yv);rng=np.random.default_rng(20261202)
    index=np.concatenate([rng.choice(pos,(5000,len(pos))),rng.choice(neg,(5000,len(neg)))],axis=1)
    # Compute AP from grouped identical thresholds, matching sklearn even for duplicated bootstrap observations.
    def boot_ap(values):
        s=values[index];label=yv[index]
        order=np.argsort(-s,axis=1,kind='stable');s=np.take_along_axis(s,order,axis=1);label=np.take_along_axis(label,order,axis=1)
        ends=np.column_stack([s[:,:-1]!=s[:,1:],np.ones(len(s),bool)])
        cum=label.cumsum(axis=1);step=np.arange(1,s.shape[1]+1)
        last=np.maximum.accumulate(np.where(ends,step,0),axis=1)
        prev=np.column_stack([np.zeros(len(s),int),last[:,:-1]])
        c0=np.take_along_axis(np.column_stack([np.zeros(len(s),int),cum]),prev,axis=1)
        ap=(ends*(cum-c0)*cum/step).sum(axis=1)/len(pos)
        for i in range(8):np.testing.assert_allclose(ap[i],average_precision_score(yv[index[i]],values[index[i]]))
        return ap
    b={label:boot_ap(v) for label,v in prob.items()}
    delta={name:parent.stats_ci(scores[a]['ap']-scores[c]['ap'],b[a]-b[c]) for a,c,name in
           [('full','no_band','full_minus_no_band'),('no_band','energy','no_band_minus_energy'),('full','energy','full_minus_energy')]}
    compact(OUT/'summary.json',dict(n_train=len(yt),n_val=len(yv),train_pos=int(yt.sum()),val_pos=int(yv.sum()),
            metric=scores,paired_ap_delta=delta,plan=artifact(OUT/'plan.json')))
    print(scores,delta)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run'))
    a=parser.parse_args().action
    with threadpool_limits(limits=2):
        if a=='prepare':prepare()
        else:run()
