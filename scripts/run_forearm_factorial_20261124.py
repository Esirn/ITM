"""Matched forearm availability and channel-identity experiments, one per GPU."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from run_patent_forearm_overnight import (
    OUT as PRIOR, SEEDS, Counter, artifact, assets, batch_inputs, co_embeddings,
    compact, encode_control, load_evaluator, load_model, measurement, normalize_imu,
    now, read, read_item, recover_from_ric_torch, sample_addressed_ddpm, verify,
)

UUID = {'side':'GPU-d37bc466-7ddc-4a40-e1e6-952a58d89004',
        'channel':'GPU-43c2f925-db05-c655-bb46-25196d0627d6'}
ARMS = {'side':('paired','left','right','off'),
        'channel':('paired','acc_swap','ori_swap','swapped')}
KEYS = ('left_rmse','right_rmse','left_peak_s','right_peak_s','jerk','matching')
DRAW = 20261112


def inputs(item, norm, arm):
    a, r = item['acceleration'], item['orientation']
    order = [1,0,2,3,4,5]
    if arm == 'acc_swap':
        a = a[:,order]
    if arm == 'ori_swap':
        r = r[:,order]
    features = normalize_imu(a,r,norm)
    mask = np.array([arm!='right',arm!='left',False,False,False,False])
    return features,mask


def sample(model,diff,encoder,backbone,item,task,norm,text,arm,job,backbone_id,noise):
    feats,mask=inputs(item,norm,arm)
    if arm in ('paired','left','right'):
        np.testing.assert_array_equal(feats,item['imu'])
    sample_item=dict(imu=feats,reference=item['reference'],sensor_mask=mask,
                     timestamps=item['timestamps'],text=task['caption'],motion=np.zeros((len(feats),263),np.float32))
    _,y=batch_inputs([sample_item],[dict(text_present=True,imu_present=True)],'cuda:0')
    y['text_embed']=torch.from_numpy(text[None,None]).cuda()
    with torch.inference_mode():
        y['imu_control'],y['imu_condition_present']=encode_control(encoder,y,mode='none')
    assert y['imu_condition_present'].item()
    del y['imu_reference']
    y.update(text_scale=2.5,imu_scale=1.,joint_scale=1.,imu_control_mode='none',
             backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
    pred,random=sample_addressed_ddpm(model,diff,y=y,lengths=y['lengths'],
        case_ids=['publication-head-val-'+task['motion_id']],sample_seed=job['sampling_seed'],backbone_id=backbone_id)
    assert random[0]['random_plan_id']==noise
    return pred[0,:,0].T.cpu().numpy(),backbone.decode_motion(pred)[0].detach().cpu().numpy()


def summarize(mode, group, ids):
    arms=ARMS[mode]
    values=np.array([[[group[i,a][k] for k in KEYS] for a in arms] for i in ids])
    assert np.isfinite(values).all()
    rng=np.random.default_rng(20261124)
    ix=rng.integers(len(ids),size=(5000,len(ids)))
    def effect(v):
        return {'mean':float(v.mean()),'ci95':np.quantile(v[ix].mean(axis=1),[.025,.975]).tolist()}
    contrasts={}
    for k,key in enumerate(KEYS):
        baseline,first,second,last=values[:,:,k].T
        contrasts[key]={arms[2]+'_minus_'+arms[1]:effect(second-first),
                        arms[1]+'_minus_paired':effect(first-baseline),
                        arms[2]+'_minus_paired':effect(second-baseline),
                        arms[1]+'_minus_'+arms[3]:effect(first-last),
                        arms[2]+'_minus_'+arms[3]:effect(second-last),
                        'factorial_interaction':effect(baseline-first-second+last)}
    return dict(n=len(ids),means={a:dict(zip(KEYS,values[:,j].mean(axis=0).tolist())) for j,a in enumerate(arms)},effects=contrasts)


def run(mode,out,repeat=False):
    old=read(PRIOR/'plan.json')
    ids=old['ids']; high=old['asymmetric40']
    draws=[20261113,20261114] if repeat else [DRAW]
    jobs=[j for j in old['jobs'] if j['sampling_seed'] in draws]
    assert len(set(ids))==157
    assert [(j['sampling_seed'],j['training_seed']) for j in jobs]==[(d,s) for d in draws for s in SEEDS]
    original=PRIOR.parent/f'patent-forearm-{mode}-20261124-v1'
    arms=ARMS[mode];total=len(jobs)*len(ids)*4
    identity=dict(mode=mode,arms=list(arms),gpu=UUID[mode],source=artifact(Path(__file__)),
                  parent=artifact(PRIOR/'plan.json'),sources=ids,first32=ids[:32],asymmetric40=high,jobs=jobs,
                  draw=DRAW,new=total//2,total=total,positive_control_replays=len(jobs))
    if repeat:
        identity.pop('draw')
        identity.update(draws=draws, original=artifact(original/'plan.json'),
                        original_summary=artifact(original/'summary.json'))
    if (out/'plan.json').exists():
        if identity!=read(out/'plan.json'):raise ValueError('Frozen plan mismatch')
    else:compact(out/'plan.json',identity)
    def publish(**fields):
        compact(out/'progress.json',dict(total=total,planned_new=total//2,updated=now().isoformat(timespec='seconds'),**fields))
    publish(status='loading',finished=0,generated=0)
    pub,_,norm,mean,std,texts,cal=assets()
    tasks={r['motion_id']:r for r in pub['examples']}
    data={i:read_item(tasks[i]) for i in ids}
    evaluator,vec=load_evaluator(pub,torch.device('cpu'))
    means=[mean,std]+[np.load(verify(pub['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    count=0; times=[]; groups=[]
    for pos,job in enumerate(jobs):
        guided,diff,encoder,backbone=load_model(pub,job,mean,std,'cuda:0')
        directory=out/job['id']
        refs=read(verify(job['references']))
        group={}
        for idx,mid in enumerate(ids,1):
            if shutil.disk_usage(out).free < 768*1024**2:raise OSError('Insufficient disk space')
            receipt=directory/'records'/(mid+'.json')
            task,item,noise=tasks[mid],data[mid],refs[mid]['noise']
            if receipt.exists():
                record=read(receipt)
                for a in arms:
                    assert record[a]['noise']==noise and record[a]['checkpoint']==job['checkpoint']
                    verify(record[a]['source'])
            else:
                start=time.monotonic()
                oldrows=read(PRIOR/'jobs'/job['id']/'records'/(mid+'.json'))
                cached={r['arm']:r for r in oldrows}
                record={}; clips={}
                for arm in arms:
                    if arm in cached:
                        r=cached[arm]
                        assert r['checkpoint']==job['checkpoint'] and r['noise']==noise
                        path=verify(r['source'])
                        if idx==1 and arm=='paired':
                            replay,_=sample(guided,diff,encoder,backbone,item,task,norm,texts[mid],'paired',job,pub['common']['backbone']['sha256'],noise)
                            with np.load(path) as z:expected=z['normalized_humanml263'][0,:,0].T
                            delta=float(np.max(np.abs(replay-expected)))
                            compact(directory/'replay.json',dict(mid=mid,normalized_max_abs=delta))
                            np.testing.assert_allclose(replay,expected,atol=3e-4,rtol=1e-5)
                        record[arm]=r
                        if pos==0:
                            if not repeat:
                                clips[arm]=read(PRIOR/'review'/(mid+'.json'))['clips'][arm]
                            else:
                                with np.load(path) as z:
                                    cached_motion=(z['motion'][0] if 'motion' in z else
                                        recover_from_ric_torch(torch.from_numpy(z['normalized']*std+mean)).numpy())
                                metrics,curves=measurement(cached_motion,item,cal)
                                np.testing.assert_allclose(metrics['left_rmse'],r['metrics']['left_rmse'],atol=3e-5,rtol=1e-5)
                                clips[arm]=dict(motion=cached_motion.round(4).tolist(),metrics=r['metrics'],curves=curves)
                        continue
                    f,motion=sample(guided,diff,encoder,backbone,item,task,norm,texts[mid],arm,job,pub['common']['backbone']['sha256'],noise)
                    np.testing.assert_allclose(recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy(),motion,atol=2e-5,rtol=0)
                    met,curves=measurement(motion,item,cal)
                    te,me=co_embeddings(evaluator,vec,[task],[f],means,Counter())
                    met['matching']=float(np.linalg.norm(te-me))
                    fp=directory/'features'/arm/(mid+'.npz');fp.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(fp,normalized=f)
                    record[arm]=dict(metrics=met,source=artifact(fp),checkpoint=job['checkpoint'],noise=noise,mid=mid,arm=arm)
                    if pos==0:clips[arm]=dict(motion=motion.round(4).tolist(),metrics=met,curves=curves)
                if pos==0:
                    compact(out/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],gt=item['gt'].round(4).tolist(),clips=clips))
                compact(receipt,record)
                times.append((time.monotonic()-start)/2)
            group.update({(mid,a):record[a]['metrics'] for a in arms})
            count+=4
            if pos==0:
                compact(out/'review_index.json',dict(ids=ids[:idx]))
                if idx==32:compact(out/'first32.json',summarize(mode,group,ids[:32]))
            eta=round(float(np.mean(times[-32:]))*(total-count)/2) if times else None
            publish(status='running',finished=count,generated=count//2,eta_seconds=eta,job=job['id'],mid=mid)
            print(now().isoformat(timespec='seconds'),job['id'],mid,f'{count}/{total} outputs, GPU {count//2}/{total//2}, ETA {eta}s',flush=True)
        compact(directory/'summary.json',dict(all157=summarize(mode,group,ids),asymmetric40=summarize(mode,group,high)))
        groups.append(group);del guided,diff,encoder,backbone
        torch.cuda.empty_cache()
    if repeat:
        for j in old['jobs']:
            if j['sampling_seed']!=DRAW:
                continue
            existing={}
            refs=read(verify(j['references']))
            for mid in ids:
                record=read(original/j['id']/'records'/(mid+'.json'))
                for a in arms:
                    r=record[a]
                    assert r['noise']==refs[mid]['noise'] and r['checkpoint']==j['checkpoint']
                    existing[mid,a]=r['metrics']
            groups.append(existing)
        assert len(groups)==9
    pooled={(i,a):{k:float(np.mean([g[i,a][k] for g in groups])) for k in KEYS} for i in ids for a in arms}
    compact(out/'summary.json',dict(all157=summarize(mode,pooled,ids),asymmetric40=summarize(mode,pooled,high),draws=([DRAW]+draws if repeat else draws),seeds=SEEDS))
    publish(status='completed',finished=count,generated=count//2,eta_seconds=0)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=tuple(UUID));p.add_argument('--repeat',action='store_true');args=p.parse_args();mode=args.mode
    assert os.environ['CUDA_VISIBLE_DEVICES']==UUID[mode]
    out=PRIOR.parent/f'patent-forearm-{mode}-20261124-v1'
    if args.repeat:
        out=PRIOR.parent/f'patent-forearm-{mode}-replication-20261124-v1'
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    with open('/tmp/itm-b0-'+UUID[mode]+'.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'summary.json').exists() and read(out/'progress.json')['status']=='completed':
            raise SystemExit(0)
        try:run(mode,out,args.repeat)
        except Exception as exc:
            path=out/'progress.json';record=read(path) if path.exists() else {}
            compact(path,dict(record,status='failed',error=repr(exc),updated=now().isoformat(timespec='seconds')))
            raise
