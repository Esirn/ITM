"""Side-specific latency and mounting robustness on the existing forearm validation grid."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from run_forearm_factorial_20261124 import KEYS, UUID, sample
from run_patent_forearm_overnight import (
    OUT as PRIOR, Counter, artifact, assets, co_embeddings, compact, load_evaluator,
    load_model, measurement, normalize_imu, now, read, read_item, recover_from_ric_torch, verify,
)

MODES = {'delay': ('side', (2,3)), 'mount': ('channel', (15,30))}
ARMS = ('paired', 'mild', 'large', 'muted')
EFFECT_KEYS = ('affected_rmse','other_rmse','affected_peak_s','other_peak_s',*KEYS)


def perturbed(item,norm,mode,slot,level,sign):
    a=item['acceleration'].copy()
    r=item['orientation'].copy()
    if mode=='delay':
        index=np.maximum(np.arange(len(a))-level,0)
        a[:,slot]=a[index,slot]
        r[:,slot]=r[index,slot]
    else:
        angle=np.deg2rad(sign*level)
        c,s=np.cos(angle),np.sin(angle)
        q=np.array([[c,0,s],[0,1,0],[-s,0,c]],dtype=r.dtype)
        r[:,slot]=r[:,slot]@q
    feats=normalize_imu(a,r,norm)
    other=np.arange(6)!=slot
    np.testing.assert_array_equal(feats[:,other],item['imu'][:,other])
    return dict(item,acceleration=a,orientation=r,imu=feats)


def summary(group,ids):
    vals=np.array([[[group[i,a][k] for k in EFFECT_KEYS] for a in ARMS] for i in ids])
    assert np.isfinite(vals).all()
    ix=np.random.default_rng(20261126).integers(len(ids),size=(5000,len(ids)))
    results={}
    for j,k in enumerate(EFFECT_KEYS):
        contrasts={}
        for ai,bi in ((1,0),(2,0),(2,1),(1,3),(2,3)):
            d=vals[:,ai,j]-vals[:,bi,j]
            contrasts[ARMS[ai]+'_minus_'+ARMS[bi]]=dict(mean=float(d.mean()),ci95=np.quantile(d[ix].mean(1),[.025,.975]).tolist())
        results[k]=contrasts
    return dict(n=len(ids),means={a:dict(zip(EFFECT_KEYS,vals[:,j].mean(axis=0).tolist())) for j,a in enumerate(ARMS)},effects=results)


def cached_motion(row,mean,std):
    with np.load(verify(row['source'])) as z:
        if 'motion' in z:
            return z['motion'][0].copy()
        return recover_from_ric_torch(torch.from_numpy(z['normalized']*std+mean)).numpy()


def assign(ids,tasks):
    order=sorted(ids,key=lambda i:hashlib.sha256(('itm-device-20261126/'+tasks[i]['source_group_id']).encode()).digest())
    return {i:dict(slot=n%2,sign=1 if (n//2)%2==0 else -1) for n,i in enumerate(order)}


def run(mode,out,prepare=False):
    parent=read(PRIOR/'plan.json')
    pub,_,norm,mean,std,texts,cal=assets()
    tasks={r['motion_id']:r for r in pub['examples']}
    ids=parent['ids'];jobs=parent['jobs']
    assert len({tasks[i]['source_group_id'] for i in ids})==len(ids)==157 and len(jobs)==9
    allocation=assign(ids,tasks)
    gpu,levels=MODES[mode]
    new=len(ids)*len(jobs)*2
    total=new*2
    plan=dict(code=artifact(Path(__file__)),sampling_code=artifact(Path(__file__).with_name('run_forearm_factorial_20261124.py')),
        protocol=artifact(PRIOR/'plan.json'),mode=mode,levels=list(levels),unit='frames_at_20Hz' if mode=='delay' else 'degrees_local_Y',
        gpu=UUID[gpu],arms=list(ARMS),allocation=allocation,ids=ids,jobs=jobs,planned_new=new,total=total)
    if (out/'plan.json').exists():
        if read(out/'plan.json')!=plan:raise ValueError('Frozen plan mismatch')
    else:compact(out/'plan.json',plan)
    data={i:read_item(tasks[i]) for i in ids}
    if prepare:
        for i in ids:
            item=data[i];a=allocation[i]
            x=perturbed(item,norm,mode,a['slot'],0,a['sign'])
            np.testing.assert_array_equal(x['imu'],item['imu'])
            for level in levels:
                x=perturbed(item,norm,mode,a['slot'],level,a['sign'])
                if mode=='mount':
                    np.testing.assert_array_equal(x['acceleration'],item['acceleration'])
                    rel=item['orientation'][:,a['slot']].transpose(0,2,1)@x['orientation'][:,a['slot']]
                    np.testing.assert_allclose(rel[:,0,2],np.sin(np.deg2rad(level*a['sign'])),atol=2e-5)
                else:
                    for k in ('acceleration','orientation'):
                        np.testing.assert_array_equal(x[k][level:,a['slot']],item[k][:-level,a['slot']])
        for j in jobs:
            verify(j['references']);verify(j['checkpoint'])
        compact(out/'preflight.json',dict(sources=157,jobs=9,unchanged_other_slots=True,physical_transform_verified=True))
        return
    assert os.environ['CUDA_VISIBLE_DEVICES']==UUID[gpu]
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    evaluator,vec=load_evaluator(pub,torch.device('cpu'))
    means=[mean,std]+[np.load(verify(pub['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
    count=0;times=[];groups=[]
    for pos,job in enumerate(jobs):
        model,diff,encoder,backbone=load_model(pub,job,mean,std,'cuda:0')
        refs=read(verify(job['references']))
        side_dir='patent-forearm-side-'+('' if job['sampling_seed']==20261112 else 'replication-')+'20261124-v1'
        directory=out/job['id'];group={}
        for idx,mid in enumerate(ids,1):
            receipt=directory/'records'/(mid+'.json');slot=allocation[mid]['slot'];sign=allocation[mid]['sign']
            noise=refs[mid]['noise']
            if receipt.exists():
                rows=read(receipt)
                for arm in ARMS:
                    assert rows[arm]['noise']==noise and rows[arm]['checkpoint']==job['checkpoint']
                    verify(rows[arm]['source'])
            else:
                if shutil.disk_usage(out).free<768*1024**2:raise OSError('Insufficient space')
                start=time.monotonic()
                cached=read(PRIOR.parent/side_dir/job['id']/'records'/(mid+'.json'))
                rows={};clips={};item=data[mid];task=tasks[mid]
                for arm in ARMS:
                    if arm in ('paired','muted'):
                        row=cached['paired' if arm=='paired' else ('right' if slot==0 else 'left')]
                        assert row['noise']==noise and row['checkpoint']==job['checkpoint'] and row['mid']==mid
                        verify(row['source'])
                        metrics=dict(row['metrics']);source=row['source']
                        if pos==0:
                            motion=cached_motion(row,mean,std)
                            check,curves=measurement(motion,item,cal)
                            np.testing.assert_allclose(check['left_rmse'],metrics['left_rmse'],atol=3e-5)
                    else:
                        condition=perturbed(item,norm,mode,slot,(levels[1] if arm=='large' else levels[0]),sign)
                        f,motion=sample(model,diff,encoder,backbone,condition,task,norm,texts[mid],'paired',job,pub['common']['backbone']['sha256'],noise)
                        np.testing.assert_allclose(recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy(),motion,atol=2e-5,rtol=0)
                        metrics,curves=measurement(motion,item,cal)
                        te,me=co_embeddings(evaluator,vec,[task],[f],means,Counter())
                        metrics['matching']=float(np.linalg.norm(te-me))
                        fp=directory/'features'/arm/(mid+'.npz');fp.parent.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(fp,normalized=f);source=artifact(fp)
                    for key in ('rmse','peak_s'):
                        metrics['affected_'+key]=metrics[('right_' if slot else 'left_')+key]
                        metrics['other_'+key]=metrics[('left_' if slot else 'right_')+key]
                    rows[arm]=dict(metrics=metrics,source=source,checkpoint=job['checkpoint'],noise=noise,mid=mid,arm=arm)
                    if pos==0:clips[arm]=dict(metrics=metrics,motion=motion.round(4).tolist(),curves=curves)
                if pos==0:
                    side='右' if slot else '左'
                    compact(out/'review'/(mid+'.json'),dict(mid=mid,caption=f'{side}侧干预 · '+task['caption'],gt=item['gt'].round(4).tolist(),clips=clips))
                compact(receipt,rows)
                times.append((time.monotonic()-start)/2)
            group.update({(mid,a):rows[a]['metrics'] for a in ARMS});count+=4
            if pos==0:
                compact(out/'review_index.json',dict(ids=ids[:idx]))
                if idx==32:compact(out/'first32.json',summary(group,ids[:32]))
            eta=round(float(np.mean(times[-32:]))*(total-count)/2) if times else None
            compact(out/'progress.json',dict(status='running',job=job['id'],finished=count,total=total,generated=count//2,planned_new=new,eta_seconds=eta,updated=now().isoformat(timespec='seconds')))
            print(now().isoformat(timespec='seconds'),job['id'],mid,f'{count}/{total} outputs, GPU {count//2}/{new}, ETA {eta}s',flush=True)
        compact(directory/'summary.json',dict(all157=summary(group,ids),asymmetric40=summary(group,parent['asymmetric40'])))
        groups.append(group);del model,diff,encoder,backbone
        torch.cuda.empty_cache()
    pooled={(i,a):{k:float(np.mean([g[i,a][k] for g in groups])) for k in EFFECT_KEYS} for i in ids for a in ARMS}
    compact(out/'summary.json',dict(all157=summary(pooled,ids),asymmetric40=summary(pooled,parent['asymmetric40']),jobs=len(groups)))
    compact(out/'progress.json',dict(status='completed',finished=total,total=total,generated=new,planned_new=new,eta_seconds=0,updated=now().isoformat(timespec='seconds')))


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=MODES);p.add_argument('--prepare',action='store_true');args=p.parse_args()
    mode=args.mode
    out=PRIOR.parent/f'patent-forearm-{mode}-20261126-v1';out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    if args.prepare:
        run(mode,out,True);return
    progress=out/'progress.json'
    gpu=UUID[MODES[mode][0]]
    assert os.environ['CUDA_VISIBLE_DEVICES']==gpu
    with open(out/'queue.lock','a') as own, open('/tmp/itm-b0-'+gpu+'.lock','a') as gpu_lock:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if progress.exists() and read(progress)['status']=='completed':return
        plan=read(out/'plan.json');verify(plan['code']);verify(plan['sampling_code'])
        counters=read(progress) if progress.exists() else dict(finished=0,total=plan['total'],generated=0,planned_new=plan['planned_new'])
        compact(progress,dict(counters,status='waiting',message='等待本卡前臂采样复核释放 GPU',eta_seconds=None,updated=now().isoformat(timespec='seconds')))
        print(now(),'waiting on physical device',gpu,flush=True)
        fcntl.flock(gpu_lock,fcntl.LOCK_EX)
        try:
            while True:
                apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()
                if gpu not in [line.strip() for line in apps]:break
                time.sleep(15)
            compact(progress,dict(counters,status='loading',message='加载冻结模型',updated=now().isoformat(timespec='seconds')))
            print(now(),'starting',mode,flush=True)
            run(mode,out)
        except Exception as exc:
            compact(progress,dict(read(progress),status='failed',error=repr(exc),updated=now().isoformat(timespec='seconds')));raise


if __name__=='__main__':main()
