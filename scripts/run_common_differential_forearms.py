"""Evaluate one combined correction against three frozen, noise-matched controls."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

import repeat_dual_forearm_feedback_20261126 as repeat
import run_dual_forearm_feedback_20261126 as first
from itm.models import common_differential_forearm_feedback as combined
from itm.models.inertial_sampling_feedback_20261105 import sample_feedback_ddpm
from run_patent_forearm_overnight import (
    Counter, artifact, assets, co_embeddings, compact, conditions, load_evaluator, load_model,
    measurement, now, read, read_item, recover_from_ric_torch, verify,
)

OUT = first.OUT.parent / 'patent-forearm-combined-20261126-v1'
ARMS = (*repeat.ARMS, 'combined')
GPU = tuple(first.GPUS.values())


def summarize(groups, ids):
    result = first.summarize(groups, ids, ARMS)
    result['weight_draw_cells'] = result.pop('weights')
    result['geometry'] = {}
    for key in repeat.QUALITY:
        keep = [i for i in ids if all(g[i][a][key] is not None for g in groups for a in ARMS)]
        summary = dict(n=len(keep))
        if keep:
            values = np.array([[[g[i][a][key] for a in ARMS] for i in keep] for g in groups]).mean(0)
            summary['means'] = dict(zip(ARMS, values.mean(0).tolist()))
            idx = np.random.default_rng(20261126).integers(len(keep),size=(5000,len(keep)))
            summary['combined_minus'] = {}
            for j, arm in enumerate(repeat.ARMS):
                delta = values[:,-1] - values[:,j]
                summary['combined_minus'][arm] = dict(mean=float(delta.mean()),ci95=np.quantile(delta[idx].mean(1),[.025,.975]).tolist())
        result['geometry'][key] = summary
    return result


def pooled(groups, plan):
    return {k:summarize(groups,ids) for k,ids in [('all157',plan['ids']),('asymmetric40',plan['asymmetric40'])]}


def controls(job, mid, noise, control, metrics):
    draw = job['sampling_seed']
    if draw==20261112:
        sources = {'paired':control}
        for arm in ('shared','local'):
            r=read(first.OUT/arm/job['id']/'records'/(mid+'.json'))
            assert (r['noise'],r['checkpoint'],r['mid'],r['control'])==(noise,job['checkpoint'],mid,control)
            assert all(metrics[arm][k]==v for k,v in r['metrics'].items())
            sources[arm]=r['source']
    else:
        r=read(repeat.OUT/str(draw)/job['id']/'records'/(mid+'.json'))
        assert (r['noise'],r['checkpoint'],r['mid'],r['sources']['paired'])==(noise,job['checkpoint'],mid,control)
        assert metrics==r['metrics']
        sources=r['sources']
    for a in ('shared','local'):
        verify(sources[a])
    return sources


def merge(plan):
    with open(OUT/'merge.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if all((OUT/str(g)/'summary.json').exists() for g in (0,1)):
            groups = [read(OUT/str(i%2)/j['id']/'cells.json') for i,j in enumerate(plan['grid'])]
            assert len(groups)==9 and all(set(g)==set(plan['ids']) for g in groups)
            compact(OUT/'summary.json',dict(pooled(groups,plan), jobs=[j['id'] for j in plan['grid']]))


def run(gpu):
    out=OUT/str(gpu)
    parent=read(first.PRIOR/'plan.json')
    grid=sorted(parent['jobs'],key=lambda j:(j['sampling_seed']==20261112,j['training_seed'],j['sampling_seed']))
    jobs=grid[gpu::2]
    ids=parent['ids']
    pub,_,norm,mean,std,texts,cal=assets()
    tasks={r['motion_id']:r for r in pub['examples']}
    assert len({tasks[i]['source_group_id'] for i in ids})==len(ids)==157 and len({j['id'] for j in grid})==9
    plan=dict(grid=grid,jobs=jobs,ids=ids,asymmetric40=parent['asymmetric40'],gpu=GPU[gpu],
              runner=artifact(Path(__file__)),feedback=artifact(Path(combined.__file__)),
              original=artifact(first.OUT/'shared'/'plan.json'),baseline=artifact(repeat.OUT/'summary.json'),
              ordered_controls=list(repeat.ARMS),primary_metrics=['left_rmse','right_rmse','relative_accel_rmse'],
              cells={str(d):artifact(repeat.OUT/str(d)/'cells.json') for d in (20261112,20261113,20261114)})
    previous=read(verify(plan['original']))
    verify(previous['feedback'])
    assert previous['ids']==ids
    if (out/'plan.json').exists() and read(out/'plan.json')!=plan:
        raise ValueError('Frozen plan changed')
    compact(out/'plan.json',plan)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    means=[mean,std]+[np.load(verify(pub['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
    evaluator,vec=load_evaluator(pub,torch.device('cpu'))
    count,total=0,len(ids)*len(jobs)
    groups,times=[],[]
    for pos,job in enumerate(jobs):
        draw=job['sampling_seed']
        historical=first.OUT/'shared' if draw==20261112 else repeat.OUT/str(draw)
        prior=read(historical/'plan.json')
        ci=prior['jobs'].index(job)
        old=read(verify(plan['cells'][str(draw)]))[ci]
        refs=read(verify(job['references']))
        path=out/job['id']
        model,diff,encoder,backbone=load_model(pub,job,mean,std,'cuda:0')
        group={}
        for idx,mid in enumerate(ids,1):
            noise=refs[mid]['noise']
            receipt=path/'records'/(mid+'.json')
            if receipt.exists():
                row=read(receipt)
                assert (row['mid'],row['checkpoint'],row['noise'])==(mid,job['checkpoint'],noise)
                verify(row['source'])
            else:
                if shutil.disk_usage(out).free<1024**3:
                    raise OSError('Less than 1 GiB free')
                start=time.monotonic()
                item=read_item(tasks[mid])
                cached,base_f,_=first.baseline(job,mid,noise)
                sources=controls(job,mid,noise,cached['source'],old[mid])
                y=conditions(item,norm,tasks[mid],texts[mid],'paired',encoder,'cuda:0')
                kwargs=dict(y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],
                            sample_seed=draw,backbone_id=pub['common']['backbone']['sha256'])
                if idx==1:
                    replay,rng=sample_feedback_ddpm(model,diff,**kwargs)
                    gap=float(np.abs(replay[0,:,0].T.cpu().numpy()-base_f).max())
                    if not np.isfinite(gap) or gap>3e-4 or rng[0]['random_plan_id']!=noise:
                        raise ValueError(f'Unmatched no-feedback replay: {gap}')
                    compact(path/'replay.json',dict(mid=mid,noise=noise,max_abs_normalized=gap))
                feedback=combined.CommonDifferentialFeedback(item,cal,mean,std,'cuda:0')
                pred,rng=sample_feedback_ddpm(model,diff,feedback=feedback,**kwargs)
                assert rng[0]['random_plan_id']==noise and len(feedback.trace)==len(first.FEEDBACK_STEPS)
                f=pred[0,:,0].T.cpu().numpy()
                motion=backbone.decode_motion(pred)[0].detach().cpu().numpy()
                np.testing.assert_allclose(recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy(),motion,atol=2e-5,rtol=0)
                met,curves=measurement(motion,item,cal)
                te,me=co_embeddings(evaluator,vec,[tasks[mid]],[f],means,Counter())
                met['matching']=float(np.linalg.norm(te-me))
                met['relative_accel_rmse']=first.side_difference(motion,item,cal)
                metrics=dict({k:met[k] for k in first.FIELDS},**repeat.geometry(motion))
                fp=path/'features'/(mid+'.npz')
                fp.parent.mkdir(exist_ok=True,parents=True)
                np.savez_compressed(fp,normalized=f)
                row=dict(mid=mid,noise=noise,checkpoint=job['checkpoint'],controls=sources,
                         metrics=metrics,trace=feedback.trace,source=artifact(fp))
                if pos==0:
                    assert draw in (20261113,20261114) and ci==0
                    sample=read(historical/'review'/(mid+'.json'))
                    assert sample['mid']==mid and all(sample['clips'][a]['metrics']==old[mid][a] for a in repeat.ARMS)
                    sample['clips']['combined']=dict(metrics=metrics,curves=curves,motion=motion.round(4).tolist())
                    compact(out/'review'/(mid+'.json'),sample)
                compact(receipt,row)
                times.append(time.monotonic()-start)
            group[mid]=dict(old[mid],combined=row['metrics'])
            count+=1
            if pos==0:
                compact(out/'review_index.json',dict(ids=ids[:idx]))
                if idx==32:
                    compact(out/'first32.json',summarize([group],ids[:32]))
            eta=round(np.mean(times[-32:])*(total-count)) if times else None
            status=dict(status='running',job=job['id'],finished=count*4,total=total*4,generated=count,
                        planned_new=total,eta_seconds=eta,updated=now().isoformat(timespec='seconds'))
            compact(out/'progress.json',status)
            print(status['updated'],job['id'],mid,f'{count}/{total}, ETA {eta}s',flush=True)
        compact(path/'cells.json',group)
        compact(path/'summary.json',pooled([group],plan))
        groups.append(group)
        del model,diff,encoder,backbone
        torch.cuda.empty_cache()
    compact(out/'summary.json',pooled(groups,plan))
    merge(plan)
    compact(out/'progress.json',dict(status,status='completed',eta_seconds=0,updated=now().isoformat(timespec='seconds')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('gpu',type=int,choices=(0,1))
    gpu=parser.parse_args().gpu
    out=OUT/str(gpu)
    out.mkdir(exist_ok=True,parents=True)
    assert os.environ['CUDA_VISIBLE_DEVICES']==GPU[gpu]
    torch.set_num_threads(2)
    with open('/tmp/itm-b0-'+GPU[gpu]+'.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'progress.json').exists() and read(out/'progress.json')['status']=='completed':
            raise SystemExit(0)
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
        if GPU[gpu] in apps.splitlines():
            raise RuntimeError('Requested GPU in use')
        total=157*(5-gpu)
        compact(out/'progress.json',dict(status='loading',finished=0,total=4*total,generated=0,planned_new=total,
                                         updated=now().isoformat(timespec='seconds')))
        try:
            run(gpu)
        except Exception as exc:
            compact(out/'progress.json',dict(read(out/'progress.json'),status='failed',error=repr(exc)))
            raise
