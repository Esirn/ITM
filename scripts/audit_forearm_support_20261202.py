"""Replay input-only scores and validate the same-marginal policy comparison."""
import argparse
from pathlib import Path
from time import sleep

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score

import probe_forearm_support_20261202 as probe
import replicate_forearm_support_20261202 as rep
from run_arm_text_probe_20261201 import artifact,compact,factorial,prior,read,verify


def check_probe():
    summary=read(probe.OUT/'summary.json')
    models=read(verify(summary['models']))
    stored={r['mid']:r for r in read(verify(summary['validation']))}
    plan=read(verify(summary['plan']))
    dataset=read(verify(plan['dataset']))
    original=read(verify(plan['archive']))
    arr=[]
    for row in dataset['records']:
        if row['split']!='val':continue
        mid=row['motion_id']
        with np.load(verify(row['input'])) as z:
            acc=z['acceleration'][:,:2].astype(float);rot=z['orientation'][:,:2].astype(float)
            x=probe.sensor_features(acc,rot,z['timestamps'].astype(float))['combined']
            y,curve=probe.targets_and_trace(z['gt'].astype(float),acc,rot,z['timestamps'].astype(float))
            assert read(probe.OUT/'traces'/(mid+'.json'))==dict(mid=mid,**curve)
        val=stored[mid]
        feat=(np.array(x)-models['combined']['mean'])/models['combined']['scale']
        for i,tag in enumerate(probe.TARGETS):
            m=models['combined']['coef'][tag]
            pred=expit(feat@np.array(m['weights'])+m['bias'])
            np.testing.assert_allclose(pred,val['scores'][tag],atol=2e-12,rtol=0)
            assert y[i]==val['labels'][tag]
        if val['archive']:
            assert mid in original['ids']
            for tag,field in probe.TARGETS.items():
                checked=[]
                for j in original['jobs']:
                    case=read(rep.priority.record_path(j['sampling_seed'],'priority',mid))
                    assert case['input']==row['input']
                    checked.append([[case['metrics'][tag][mode][k] for k in (field,'mean_side_rmse','jerk')]
                                    for mode in probe.MODES])
                np.testing.assert_allclose(np.mean(checked,axis=0),val['archive'][tag]['outcomes'])
        arr.append(val)
    aux={}
    for tag in probe.TARGETS:
        label=np.array([r['labels'][tag] for r in arr]);score=np.array([r['scores'][tag] for r in arr])
        expected=probe.scoring(label,score)
        for k,v in expected.items():np.testing.assert_allclose(summary['metrics']['combined'][tag][k],v)
        # Sensitivity check, leaving every positive out once without retraining.
        pos=np.flatnonzero(label)
        ap=[average_precision_score(np.delete(label,i),np.delete(score,i)) for i in pos]
        aux[tag]=dict(n_positive=len(pos),leave_one_val_positive_out_ap_range=[min(ap),max(ap)])
        logged=[r['archive'][tag] for r in arr if r['archive']]
        n=len(logged)
        values=np.array([r['outcomes'] for r in logged])
        choice=[probe.MODES.index(r['mode']) for r in logged]
        # Enumerate every source × donor assignment once. Its average is the exact marginal mixture.
        mix=values[:,choice,:].mean((0,1))
        selected=values[np.arange(n),choice].mean(0)
        np.testing.assert_allclose(mix,summary['policy'][tag]['means']['same_dose_mix'])
        np.testing.assert_allclose(selected,summary['policy'][tag]['means']['selected'])
    compact(probe.OUT/'audit.json',dict(n=len(arr),scores=2*len(arr),traces=len(arr),archive_outputs_checked=32*2*2*3,
            validation_sensitivity=aux,report=artifact(probe.OUT/'summary.json')))


def check_replication():
    plan=read(rep.OUT/'plan.json')
    summary=read(rep.OUT/'summary.json')
    pub,_,_,mean,std,_,cal=prior.assets()
    tasks={r['motion_id']:r for r in pub['examples']}
    refs=read(verify(plan['job']['references']))
    val={r['mid']:r for r in read(verify(read(verify(plan['support']))['validation']))}
    checks=[]
    values=[]
    choice=[]
    for mid in plan['ids']:
        task=tasks[mid];obs=prior.read_item(task)
        rec=read(rep.OUT/'records'/(mid+'.json'));view=read(rep.OUT/'review'/(mid+'.json'))
        assert rec['input']==task['input'] and rec['noise']==refs[mid]['noise']
        assert val[mid]['archive'] is None and val[mid]['scores']['repeat']==plan['source_scores'][mid]
        assert rec['metrics']==view['metrics'] and rec['chosen']==plan['choices'][mid]
        p=val[mid]['scores']['repeat']
        assert rec['chosen']==('text' if p<=.3 else 'demo' if p>=.7 else 'fixed')
        np.testing.assert_allclose(view['gt'],obs['gt'],atol=.000051,rtol=0)
        for mode in rep.MODES:
            with np.load(verify(rec['features'][mode])) as z:
                assert (str(z['noise']),str(z['method']),str(z['caption']))==(rec['noise'],mode,plan['caption'])
                f=z['normalized']
            motion,sensed=factorial.study.timing.evaluate(f,mean,std,obs,cal)
            met=dict(sensed,**rep.priority.metrics.behavioral(motion))
            met['mean_side_rmse']=(met['left_rmse']+met['right_rmse'])/2
            np.testing.assert_allclose(view['motions'][mode],motion,atol=.000051,rtol=0)
            np.testing.assert_allclose([met[k] for k in rep.FIELDS],[rec['metrics'][mode][k] for k in rep.FIELDS])
            checks.append(rec['features'][mode]['sha256'])
        choice.append(rep.MODES.index(rec['chosen']))
        values.append([[rec['metrics'][m][k] for k in rep.FIELDS] for m in rep.MODES])
    vv=np.array(values);selected=vv[np.arange(len(vv)),choice].mean(0);mix=vv[:,choice,:].mean((0,1))
    for j,k in enumerate(rep.FIELDS):
        np.testing.assert_allclose(summary['means']['same_dose_mix'][k],mix[j],atol=1e-10)
        np.testing.assert_allclose(summary['effects']['same_dose_mix'][k]['mean'],selected[j]-mix[j],atol=1e-10)
    assert len(set(checks))==87
    compact(rep.OUT/'audit.json',dict(n=len(plan['ids']),features=len(checks),review_files=len(values),
                                     summary=artifact(rep.OUT/'summary.json'),runner=artifact(Path(__file__))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('probe','replication','watch'))
    action=parser.parse_args().action;torch.set_num_threads(1)
    if action=='probe':check_probe()
    else:
        if action=='watch':
            while not (rep.OUT/'summary.json').exists():
                if read(rep.OUT/'progress.json')['status']=='stopped':raise RuntimeError('Generation stopped')
                sleep(4)
        check_replication()
