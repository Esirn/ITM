"""32 fixed test conditions, ten draws per weight and four matched feedback methods."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

import run_test_forearm_seed_grid_20261127 as grid
from run_test_forearm_seed_grid_20261127 import dev, pilot, read, verify, artifact, compact
from itm.data.random_plan import sampling_noise
from publication_multimodality_metrics import pairwise_embedding_distance

OUT = grid.OUT.parent/'patent-forearm-conditional-mm-20261127-v1'
DRAWS = list(range(20261112,20261122))
WEIGHTS = [20261012,20261013,20261014]
MM = pilot.ROOT/'docs/itm_rework/protocol/publication_multimodality_20261019_v1/plan.json'
LEGS = [1,2,4,5,7,8,10,11]


def folder(w,d):
    return OUT/str(w)/str(d)


def noise_id(task, draw, backbone):
    shape=(1,263,1,task['frames'])
    addresses=[sampling_noise(shape,backbone_id=backbone,case_id='publication-head-test-'+task['motion_id'],
                              sample_seed=draw,step=i)[1] for i in [-1,*range(999,0,-1)]]
    return hashlib.sha256(json.dumps(addresses,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def prepare():
    parent=read(grid.OUT/'plan.json')
    pilot_plan=read(verify(parent['pilot_plan']))
    original=pilot_plan['job']
    ids=parent['ids'][:32]
    historical={}
    for job in [original,*parent['jobs']]:
        w,d=job['training_seed'],job['sampling_seed']
        cells=historical.setdefault(str(w),{})
        receipts={}
        for idx,mid in enumerate(ids):
            if job==original:
                directory=pilot.OUT/str(idx%2)
            else:
                directory=grid.OUT/str(parent['jobs'].index(job)%2)/job['id']
            path=directory/'records'/(mid+'.json')
            row=read(path)
            assert (row['mid'],row['noise'],row['checkpoint'],row['input'])==(mid,parent['noise'][str(d)][mid],
                    job['checkpoint'],pilot_plan['references'][mid]['input'])
            verify(row['source'])
            review=directory/'review'/(mid+'.json')
            assert review.is_file()
            receipts[mid]=dict(record=artifact(path),review=str(review.relative_to(grid.OUT.parent)))
        cells[str(d)]=receipts
    weights=[next(j for j in [original,*parent['jobs']] if j['training_seed']==w) for w in WEIGHTS]
    mm=read(MM)
    plan=dict(ids=ids,draws=DRAWS,weights=weights,historical=historical,official_pairs=mm['official_9pairs'],
              metric_protocol=artifact(MM),grid_plan=artifact(grid.OUT/'plan.json'),grid_result=artifact(grid.OUT/'summary.json'),
              runner=artifact(Path(__file__)),arms=list(dev.ARMS),reused=1152,planned_new=2688)
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=plan:
        raise ValueError('Plan changed')
    compact(OUT/'plan.json',plan)


def spread(p):
    return float(np.sqrt(np.square(p-p.mean(axis=0)).sum(-1).mean()))


def assess(rows,task,evaluator,vec,means,pairs):
    result={}
    features=[{} for _ in rows]
    for data,row in zip(features,rows):
        with np.load(verify(row['source'])) as z:
            data.update({a:z[a] for a in dev.ARMS})
    for arm in dev.ARMS:
        f=[v[arm] for v in features]
        _,emb=dev.co_embeddings(evaluator,vec,[task]*len(rows),f,means,dev.Counter())
        emb=emb.astype(np.float64)
        joints=np.stack([dev.recover_from_ric_torch(torch.from_numpy(v*means[1]+means[0])).numpy() for v in f]).astype(np.float64)
        relative=joints-joints[:,:,:1]
        m=dict(mm45=pairwise_embedding_distance(emb),mm9=float(np.mean([np.linalg.norm(emb[i]-emb[j]) for i,j in pairs])),
               leg_spread=spread(relative[:,:,LEGS]),arm_spread=spread(relative[:,:,[18,19,20,21]]),
               root_spread=spread(joints[:,:,:1]))
        for k in ('left_rmse','right_rmse','relative_accel_rmse','matching','jerk'):
            m[k]=float(np.mean([r['metrics'][arm][k] for r in rows]))
        if not np.isfinite(list(m.values())).all():
            raise ValueError('Nonfinite condition metric')
        result[arm]=m
    return result


def summarize(groups,ids):
    fields=list(groups[0][ids[0]][dev.ARMS[0]])
    values=np.array([[[[g[i][a][k] for k in fields] for a in dev.ARMS] for i in ids] for g in groups]).mean(0)
    idx=np.random.default_rng(20261127).integers(len(ids),size=(5000,len(ids)))
    result=dict(sources=len(ids),weights=len(groups),draws=10,means={a:dict(zip(fields,values[:,j].mean(0).tolist()))
                                                                  for j,a in enumerate(dev.ARMS)},effects={})
    for j,arm in enumerate(dev.ARMS[:-1]):
        d=values[:,-1]-values[:,j]
        ci=np.quantile(d[idx].mean(1),[.025,.975],axis=0)
        result['effects']['combined_minus_'+arm]={k:dict(mean=float(d[:,n].mean()),ci95=ci[:,n].tolist()) for n,k in enumerate(fields)}
    return result


def merge(plan,w):
    with open(OUT/'merge.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        root=OUT/str(w)
        if (root/'summary.json').exists() or not all((root/'conditions'/(i+'.json')).exists() for i in plan['ids']):
            return
        group={i:read(root/'conditions'/(i+'.json')) for i in plan['ids']}
        compact(root/'summary.json',summarize([group],plan['ids']))
        if all((OUT/str(weight)/'summary.json').exists() for weight in WEIGHTS):
            groups=[{i:read(OUT/str(weight)/'conditions'/(i+'.json')) for i in plan['ids']} for weight in WEIGHTS]
            compact(OUT/'summary.json',summarize(groups,plan['ids']))


def run(gpu):
    plan=read(OUT/'plan.json')
    verify(plan['runner'])
    parent=read(verify(plan['grid_plan']))
    original=read(verify(parent['pilot_plan']))
    verify(original['runner']);verify(parent['runner'])
    frozen=read(verify(original['validation_plan']))
    verify(frozen['feedback']);verify(read(verify(frozen['original']))['feedback']);verify(original['calibration'])
    test=read(verify(original['test']))
    tasks={e['motion_id']:e for e in test['examples']}
    with np.load(verify(original['cache'])) as z:
        texts=dict(zip(z['ids'].tolist(),z['text']))
    pub,_,norm,mean,std,_,cal=dev.assets()
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('highest')
    evaluator,vec=dev.load_evaluator(test,torch.device('cpu'))
    means=[mean,std]+[np.load(verify(test['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
    backbone=pub['common']['backbone']['sha256']
    evaluation=(evaluator,vec,means,norm,cal,backbone)
    times,noise_cache=[],{}
    finished=0
    for job in plan['weights']:
        w=job['training_seed']
        models=dev.load_model(pub,job,mean,std,'cuda:0')
        for mid in plan['ids'][gpu::2]:
            task=tasks[mid]
            item=dev.read_item(task)
            rows=[]; available={}
            for d in DRAWS:
                if d in DRAWS[:3]:
                    source=plan['historical'][str(w)][str(d)][mid]
                    row=read(verify(source['record']))
                    available[str(d)]=source['review']
                    if d==DRAWS[0] and (mid,d) not in noise_cache:
                        assert noise_id(task,d,backbone)==row['noise']
                        noise_cache[mid,d]=row['noise']
                else:
                    directory=folder(w,d)
                    path=directory/'records'/(mid+'.json')
                    if (mid,d) not in noise_cache:
                        noise_cache[mid,d]=noise_id(task,d,backbone)
                    noise=noise_cache[mid,d]
                    if path.exists():
                        row=read(path);verify(row['source'])
                    else:
                        if shutil.disk_usage(OUT).free<1024**3:
                            raise OSError('Less than 1 GiB free')
                        start=time.monotonic()
                        row=grid.sample_source(directory,task,item,texts[mid],models,evaluation,dict(job,sampling_seed=d),noise,True)
                        times.append(time.monotonic()-start)
                    assert row['noise']==noise
                    available[str(d)]=str((directory/'review'/(mid+'.json')).relative_to(grid.OUT.parent))
                    finished+=4
                assert (row['checkpoint'],row['mid'],row['input'])==(job['checkpoint'],mid,task['input'])
                rows.append(row)
                compact(OUT/str(w)/'available'/(mid+'.json'),available)
                if d not in DRAWS[:3]:
                    eta=round(np.mean(times[-20:])*(1344-finished)/4) if times else None
                    progress=dict(status='running',generated=finished,planned_new=1344,mid=mid,weight=w,draw=d,
                                  eta_seconds=eta,updated=dev.now().isoformat(timespec='seconds'))
                    compact(OUT/str(gpu)/'progress.json',progress)
                    print(progress['updated'],mid,w,d,f'{finished}/1344, ETA {eta}s',flush=True)
            assert len({r['noise'] for r in rows})==10
            compact(OUT/str(w)/'conditions'/(mid+'.json'),assess(rows,task,evaluator,vec,means,plan['official_pairs']))
        merge(plan,w)
        del models
        torch.cuda.empty_cache()
    compact(OUT/str(gpu)/'progress.json',dict(progress,status='completed',eta_seconds=0,updated=dev.now().isoformat(timespec='seconds')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('prepare','0','1'))
    action=parser.parse_args().action
    if action=='prepare':
        prepare()
    else:
        i=int(action);out=OUT/action
        assert os.environ['CUDA_VISIBLE_DEVICES']==dev.GPU[i]
        torch.set_num_threads(2)
        with open('/tmp/itm-b0-'+dev.GPU[i]+'.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (out/'progress.json').exists() and read(out/'progress.json')['status']=='completed':
                raise SystemExit(0)
            if dev.GPU[i] in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines():
                raise RuntimeError('Requested GPU in use')
            compact(out/'progress.json',dict(status='loading',generated=0,planned_new=1344,updated=dev.now().isoformat(timespec='seconds')))
            try:
                run(i)
            except Exception as exc:
                compact(out/'progress.json',dict(read(out/'progress.json'),status='failed',error=repr(exc)))
                raise
