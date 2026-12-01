"""Can the two forearm IMUs indicate support for an explicit arm instruction?"""
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import periodogram
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import run_arm_priority_20261201 as priority
from run_arm_text_probe_20261201 import artifact,compact,read,verify

OUT=priority.OUT.parent/'arm-support-20261202-v1'
VIEWS=('duration','acceleration','orientation','combined')
TARGETS={'repeat':'both_repeat','up':'overhead_fraction'}
MODES=('text','fixed','demo')
BANDS=((.25,.75),(.75,1.5),(1.5,3.),(3.,8.))
REPS=5000


def prepare():
    old=read(priority.OUT/'plan.json')
    pub=read(verify(old['publication']))
    plan=dict(dataset=pub['dataset'], archive=artifact(priority.OUT/'plan.json'), archive_summary=artifact(priority.OUT/'summary.json'),
              archive_audit=artifact(priority.OUT/'audit.json'), runner=artifact(Path(__file__)), targets=TARGETS, views=VIEWS,
              features='All views include log duration. Acceleration: bilateral world vertical and norm; orientation: world up in each sensor frame and angular speed. Mean, SD, 10/50/90% quantiles and bands for dynamic channels.',
              model='StandardScaler and unweighted L2 logistic regression C=1 fit only on 1280 train sources; no validation hyperparameter search.',
              labels='Repeat: each wrist has at least two inherited torso-relative peaks. Up: both wrists above the head joint on at least half the frames.',
              cutoffs=[.3,.7], seeds=[20261113,20261114], policy='For a positive arm prompt when the user favors text: p<=.30 text(.25); .30<p<.70 fixed(.50); p>=.70 demo(1). Only combined predictor selects. Reference is fixed half or an independently assigned mixture with exactly the same marginal dose frequencies in expectation.',
              outcomes='On 32 archived sources average two draws per source. Paired source bootstrap (5000), recomputing frequencies in each resample. Both benefits over the dose-matched mixture require task CI above zero and sensor RMSE CI below zero.',
              assessment='On 157 validation sources report AP vs prevalence, AUROC, Brier, and counts at p=.5; interpret rare positives with counts. No subject-independent, test or real-device inference.')
    path=OUT/'plan.json'
    if path.exists() and read(path)!=priority.readable(plan):
        raise ValueError('Conflicting frozen probe')
    compact(path,plan)


def stats(series,frequency=None):
    v=np.asarray(series,dtype=float)
    features=[v.mean(),v.std(),*np.quantile(v,[.1,.5,.9])]
    if frequency is not None:
        hz,power=periodogram(v,fs=frequency,scaling='spectrum')
        features.extend(np.log1p(power[(hz>=a)&(hz<b)].sum()) for a,b in BANDS)
    return features


def sensor_features(acc,rot,times):
    times=np.asarray(times,dtype=float)
    dt=np.diff(times)
    np.testing.assert_allclose(dt,.05,atol=2e-6,rtol=0)
    rate=1/np.median(dt)
    n=len(times)
    assert acc.shape==(n,2,3) and rot.shape==(n,2,3,3)
    duration=[np.log(times[-1]-times[0])]
    acceleration=[]
    orientation=[]
    for side in (0,1):
        a=acc[:,side]
        acceleration.extend(stats(np.linalg.norm(a,axis=-1),rate))
        acceleration.extend(stats(a[:,1],rate))
        rotation=rot[:,side]
        for projection in rotation[:,1,:].T:
            orientation.extend(stats(projection))
        cosine=(np.einsum('tij,tij->t',rotation[:-1],rotation[1:])-1)/2
        speed=np.arccos(np.clip(cosine,-1.,1.))/dt
        orientation.extend(stats(speed,rate))
    return dict(duration=duration,acceleration=duration+acceleration,orientation=duration+orientation,
                combined=duration+acceleration+orientation)


def targets_and_trace(gt,acc,rot,times):
    up=gt[:,12]-gt[:,0]
    up/=np.linalg.norm(up,axis=1,keepdims=True)
    wrists=gt[:,[20,21]]
    rel_chest=((wrists-gt[:,9,None])*up[:,None]).sum(-1)
    rel_head=((wrists-gt[:,15,None])*up[:,None]).sum(-1)
    values=priority.metrics.behavioral(gt)
    assert abs(values['overhead_fraction']-(rel_head.min(axis=1)>0).mean())<1e-9
    labels=[int(values['both_repeat']),int(values['overhead_fraction']>=.5)]
    trace=dict(t=times.round(3).tolist(),accel=np.linalg.norm(acc,axis=-1).round(3).tolist(),
               vertical_axis=rot[:,:,1,0].round(4).tolist(),chest=rel_chest.round(4).tolist(),head=rel_head.round(4).tolist())
    return labels,trace


def features(plan):
    dataset=read(verify(plan['dataset']))
    rows={s:[] for s in ('train','val')}
    ids=set(); groups={'train':set(),'val':set()}
    for record in dataset['records']:
        mid,split=record['motion_id'],record['split']
        group=record['source_group_id']
        assert mid not in ids and group not in groups[split]
        ids.add(mid);groups[split].add(group)
        with np.load(verify(record['input'])) as z:
            a=z['acceleration'][:,:2].astype(float)
            rot=z['orientation'][:,:2].astype(float)
            t=z['timestamps'].astype(float)
            x=sensor_features(a,rot,t)
            label,trace=targets_and_trace(z['gt'].astype(float),a,rot,t)
        if split=='val':
            compact(OUT/'traces'/(mid+'.json'),dict(mid=mid,**trace))
        rows[split].append(dict(mid=mid,group=group,x=x,label=label,input=record['input']))
    assert len(groups['train'])==1280 and len(groups['val'])==157 and groups['train'].isdisjoint(groups['val'])
    return rows


def scoring(y,p):
    tn,fp,fn,tp=confusion_matrix(y,p>=.5,labels=[0,1]).ravel().tolist()
    return dict(ap=float(average_precision_score(y,p)),auc=float(roc_auc_score(y,p)),
                brier=float(brier_score_loss(y,p)),tn=tn,fp=fp,fn=fn,tp=tp)


def fit(rows):
    y_train,y_val=[np.array([r['label'] for r in rows[s]]) for s in ('train','val')]
    assert np.all((y_train.sum(0)>0)&(y_val.sum(0)>0))
    models={}
    results={}
    scores={r['mid']:{} for r in rows['val']}
    for view in VIEWS:
        train,val=[np.array([r['x'][view] for r in rows[s]]) for s in ('train','val')]
        assert np.isfinite(train).all() and np.isfinite(val).all()
        scaler=StandardScaler().fit(train)
        xt=scaler.transform(train);xv=scaler.transform(val)
        models[view]=dict(scale=scaler.scale_.tolist(),mean=scaler.mean_.tolist(),coef={})
        results[view]={}
        for i,tag in enumerate(TARGETS):
            clf=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000,tol=1e-8).fit(xt,y_train[:,i])
            assert clf.n_iter_.max()<clf.max_iter
            prob=clf.predict_proba(xv)[:,1]
            coef=clf.coef_[0]; bias=clf.intercept_.item()
            np.testing.assert_allclose(1/(1+np.exp(-np.clip(xv@coef+bias,-700,700))),prob,rtol=1e-10)
            models[view]['coef'][tag]=dict(weights=coef.tolist(),bias=bias)
            results[view][tag]=scoring(y_val[:,i],prob)
            if view=='combined':
                for row,p in zip(rows['val'],prob):scores[row['mid']][tag]=float(p)
    return models,results,scores


def stats_ci(observed,values):
    return dict(mean=float(observed),ci95=np.quantile(values,[.025,.975]).tolist())


def routing(plan,rows,scores):
    archive=read(verify(plan['archive']))
    n=len(archive['ids'])
    assert n==32 and set(archive['ids'])<=scores.keys()
    val={r['mid']:r for r in rows['val']}
    steps=np.random.default_rng(20261202).integers(n,size=(REPS,n))
    result={}
    sources={}
    for tag,field in TARGETS.items():
        all_metrics=[]
        choices=[]
        for mid in archive['ids']:
            p=scores[mid][tag]
            k=0 if p<=plan['cutoffs'][0] else 2 if p>=plan['cutoffs'][1] else 1
            choices.append(k)
            values=[]
            for job in archive['jobs']:
                rec=read(priority.record_path(job['sampling_seed'],'priority',mid))
                assert (rec['input'],rec['source_group'])==(val[mid]['input'],val[mid]['group'])
                values.append([[rec['metrics'][tag][m][metric] for metric in (field,'mean_side_rmse','jerk')] for m in MODES])
            matrix=np.mean(values,axis=0)
            all_metrics.append(matrix)
            sources.setdefault(mid,{})[tag]=dict(mode=MODES[k],outcomes=matrix.tolist())
        outcomes=np.array(all_metrics);choices=np.array(choices)
        selected=outcomes[np.arange(n),choices]
        means=outcomes.mean(0)
        boot_modes=outcomes[steps].mean(1)
        chosen_boot=selected[steps].mean(1)
        weights=np.array([(choices==k).mean() for k in range(3)])
        w_boot=np.stack([(choices[steps]==k).mean(1) for k in range(3)],axis=1)
        mixture=weights@means
        mix_boot=(w_boot[:,:,None]*boot_modes).sum(1)
        comp={}
        for label,ref,boot in [('fixed',means[1],boot_modes[:,1]),('same_dose_mix',mixture,mix_boot)]:
            diff=selected.mean(0)-ref
            reps=chosen_boot-boot
            comp[label]={k:stats_ci(diff[i],reps[:,i]) for i,k in enumerate(('behavior','rmse','jerk'))}
        ci=comp['same_dose_mix']
        result[tag]=dict(counts=dict(zip(MODES,np.bincount(choices,minlength=3).tolist())),
                         means=dict(**dict(zip(MODES,means.tolist())),selected=selected.mean(0).tolist(),same_dose_mix=mixture.tolist()),
                         difference=comp,both_gains_over_mix=bool(ci['behavior']['ci95'][0]>0 and ci['rmse']['ci95'][1]<0))
    return result,sources


def run():
    plan=read(OUT/'plan.json')
    for k in ('runner','archive','archive_summary','archive_audit'):
        verify(plan[k])
    rows=features(plan)
    models,metrics,scores=fit(rows)
    route,archive_rows=routing(plan,rows,scores)
    counts={split:dict(zip(TARGETS,np.array([r['label'] for r in items]).sum(0).tolist())) for split,items in rows.items()}
    compact(OUT/'models.json',models)
    compact(OUT/'validation.json',[dict(mid=r['mid'],labels=dict(zip(TARGETS,r['label'])),scores=scores[r['mid']],archive=archive_rows.get(r['mid']))
                                   for r in rows['val']])
    compact(OUT/'summary.json',dict(n_train=1280,n_val=157,n_priority=32,positive=counts,metrics=metrics,policy=route,
                                    plan=artifact(OUT/'plan.json'),models=artifact(OUT/'models.json'),validation=artifact(OUT/'validation.json')))
    print('Measured 1,437 unique input clips; predicted 157; evaluated 32 paired source decisions per prompt.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','run'])
    action=parser.parse_args().action
    with threadpool_limits(limits=2):
        if action=='prepare':prepare()
        else:run()
