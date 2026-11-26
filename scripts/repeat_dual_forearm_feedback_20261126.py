"""Cross-draw replication of the frozen dual-forearm feedback comparison."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

import run_dual_forearm_feedback_20261126 as first
from itm.models import dual_forearm_feedback
from itm.models.inertial_sampling_feedback_20261105 import PARENTS, sample_feedback_ddpm
from run_patent_forearm_overnight import (
    Counter, artifact, assets, co_embeddings, compact, conditions, load_evaluator, load_model,
    measurement, now, read, read_item, recover_from_ric_torch, verify,
)

OUT = first.OUT.parent / 'patent-forearm-feedback-repeat-20261126-v1'
ARMS = ('paired', 'shared', 'local')
DEVICES = {20261113:first.GPUS['shared'], 20261114:first.GPUS['local']}
QUALITY = ('bone_length_sd_m', 'contact_coverage', 'contact_speed_m_s', 'penetration_m')


def geometry(motion):
    p = motion.astype(np.float64)
    feet = p[:, [7, 10, 8, 11]]
    contact = feet[:-1, :, 1] < .05
    speed = np.linalg.norm(np.diff(feet[:, :, [0, 2]], axis=0)*20, axis=-1)
    bones = np.linalg.norm(p[:, 1:]-p[:, PARENTS[1:]], axis=-1)
    return dict(bone_length_sd_m=float(bones.std(axis=0).mean()), contact_coverage=float(contact.mean()),
                contact_speed_m_s=float(speed[contact].mean()) if contact.any() else None,
                penetration_m=float(np.maximum(-feet[:, :, 1], 0).mean()))


def report(groups, ids):
    result = first.summarize(groups, ids, ARMS)
    result['weight_draw_cells'] = result.pop('weights')
    result['geometry'] = {}
    for key in QUALITY:
        keep = [i for i in ids if all(g[i][a][key] is not None for g in groups for a in ARMS)]
        detail = dict(n=len(keep))
        if keep:
            values = np.array([[[g[i][a][key] for a in ARMS] for i in keep] for g in groups]).mean(0)
            detail['means'] = dict(zip(ARMS, values.mean(0).tolist()))
            index = np.random.default_rng(20261126).integers(len(keep), size=(5000, len(keep)))
            detail['effects'] = {}
            for a,b in ((1,0),(2,0),(2,1)):
                delta = values[:, a] - values[:, b]
                detail['effects'][ARMS[a]+'_minus_'+ARMS[b]] = dict(mean=float(delta.mean()),
                    ci95=np.quantile(delta[index].mean(1), [.025,.975]).tolist())
        result['geometry'][key] = detail
    return result


def collect(plan, groups):
    return {label:report(groups, subset) for label,subset in
            [('all157',plan['ids']),('asymmetric40',plan['asymmetric40'])]}


def original():
    plan = read(first.OUT/'local'/'plan.json')
    _, _, _, mean, std, _, _ = assets()
    groups = []
    for job in plan['jobs']:
        refs = read(verify(job['references']))
        group = {}
        for mid in plan['ids']:
            noise = refs[mid]['noise']
            cached, _, control = first.baseline(job, mid, noise)
            arms = {}
            for mode in ARMS[1:]:
                row = read(first.OUT/mode/job['id']/'records'/(mid+'.json'))
                assert (row['mid'],row['noise'],row['checkpoint'],row['control']) == (mid,noise,job['checkpoint'],cached['source'])
                if arms:
                    assert all(arms['paired'][k]==v for k,v in row['baseline'].items())
                else:
                    arms['paired'] = dict(row['baseline'], **geometry(control))
                with np.load(verify(row['source'])) as z:
                    motion = recover_from_ric_torch(torch.from_numpy(z['normalized']*std+mean)).numpy()
                arms[mode] = dict(row['metrics'], **geometry(motion))
            group[mid] = arms
        groups.append(group)
    summary = collect(plan, groups)
    assert summary['all157']['means']==read(first.OUT/'summary.json')['all157']['means']
    compact(OUT/'20261112'/'cells.json', groups)
    compact(OUT/'20261112'/'summary.json', summary)


def combine(plan):
    with open(OUT/'combine.lock','a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dirs = [OUT/str(d) for d in (20261112,*DEVICES)]
        if all((d/'summary.json').exists() for d in dirs):
            groups = [g for d in dirs for g in read(d/'cells.json')]
            assert len(groups)==9
            compact(OUT/'summary.json', dict(collect(plan,groups), sampling_seeds=[20261112,*DEVICES],
                    training_seeds=[j['training_seed'] for j in plan['jobs']], sources=157))


def run(draw, out):
    pub, _, norm, mean, std, texts, cal = assets()
    prior = read(first.PRIOR/'plan.json')
    jobs = [j for j in prior['jobs'] if j['sampling_seed']==draw]
    ids = prior['ids']
    tasks = {r['motion_id']:r for r in pub['examples']}
    assert len(ids)==len({tasks[i]['source_group_id'] for i in ids})==157 and len(jobs)==3
    original_plan = read(first.OUT/'shared'/'plan.json')
    verify(original_plan['runner'])
    verify(original_plan['feedback'])
    assert ids==original_plan['ids'] and [j['checkpoint'] for j in jobs]==[j['checkpoint'] for j in original_plan['jobs']]
    plan = dict(ids=ids, jobs=jobs, asymmetric40=prior['asymmetric40'], gpu=DEVICES[draw], draw=draw,
                protocol=artifact(first.PRIOR/'plan.json'), original_plan=artifact(first.OUT/'shared'/'plan.json'),
                code=artifact(Path(__file__)), implementation=artifact(Path(dual_forearm_feedback.__file__)),
                arms=list(ARMS), added_samples=942, reused_samples=471)
    if (out/'plan.json').exists() and read(out/'plan.json')!=plan:
        raise ValueError('Run identity mismatch')
    compact(out/'plan.json',plan)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    means = [mean,std]+[np.load(verify(pub['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
    evaluator, vec = load_evaluator(pub,torch.device('cpu'))
    groups, times = [], []
    count = 0
    for pos,job in enumerate(jobs):
        model,diff,encoder,backbone = load_model(pub,job,mean,std,'cuda:0')
        refs = read(verify(job['references']))
        group = {}
        for idx,mid in enumerate(ids,1):
            receipt = out/job['id']/'records'/(mid+'.json')
            noise = refs[mid]['noise']
            if receipt.exists():
                row = read(receipt)
                assert (row['mid'],row['noise'],row['checkpoint'])==(mid,noise,job['checkpoint'])
                for source in row['sources'].values():
                    verify(source)
            else:
                if shutil.disk_usage(out).free<1024**3:
                    raise OSError('Less than 1 GiB free')
                start = time.monotonic()
                item = read_item(tasks[mid])
                cached, f0, control = first.baseline(job,mid,noise)
                y = conditions(item,norm,tasks[mid],texts[mid],'paired',encoder,'cuda:0')
                kwargs = dict(y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],
                              sample_seed=draw,backbone_id=pub['common']['backbone']['sha256'])
                if idx==1:
                    replay,rng = sample_feedback_ddpm(model,diff,**kwargs)
                    gap = float(np.abs(replay[0,:,0].T.cpu().numpy()-f0).max())
                    if not np.isfinite(gap) or gap>3e-4 or rng[0]['random_plan_id']!=noise:
                        raise ValueError(f'Control replay failed: {gap}')
                    compact(out/job['id']/'replay.json',dict(mid=mid,noise=noise,max_abs_normalized=gap))
                clips,metrics,traces = {},{},{}
                sources = {'paired':cached['source']}
                for arm in ARMS:
                    if arm=='paired':
                        motion=control
                        met,curves=measurement(motion,item,cal)
                        for k in first.KEYS:
                            if k!='matching':
                                np.testing.assert_allclose(met[k],cached['metrics'][k],rtol=0,atol=2e-5)
                        met['matching']=cached['metrics']['matching']
                    else:
                        feedback=dual_forearm_feedback.DualForearmFeedback(arm,item,cal,mean,std,'cuda:0')
                        pred,rng=sample_feedback_ddpm(model,diff,feedback=feedback,**kwargs)
                        assert rng[0]['random_plan_id']==noise and len(feedback.trace)==len(first.FEEDBACK_STEPS)
                        f=pred[0,:,0].T.cpu().numpy()
                        motion=backbone.decode_motion(pred)[0].detach().cpu().numpy()
                        np.testing.assert_allclose(recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy(),motion,atol=2e-5,rtol=0)
                        met,curves=measurement(motion,item,cal)
                        te,me=co_embeddings(evaluator,vec,[tasks[mid]],[f],means,Counter())
                        met['matching']=float(np.linalg.norm(te-me))
                        fp=out/job['id']/'features'/arm/(mid+'.npz')
                        fp.parent.mkdir(exist_ok=True,parents=True)
                        np.savez_compressed(fp,normalized=f)
                        sources[arm]=artifact(fp)
                        traces[arm]=feedback.trace
                    met['relative_accel_rmse']=first.side_difference(motion,item,cal)
                    metrics[arm]=dict({k:met[k] for k in first.FIELDS}, **geometry(motion))
                    if pos==0:
                        clips[arm]=dict(metrics=metrics[arm],motion=motion.round(4).tolist(),curves=curves)
                row=dict(mid=mid,noise=noise,checkpoint=job['checkpoint'],sources=sources,metrics=metrics,traces=traces)
                if pos==0:
                    compact(out/'review'/(mid+'.json'),dict(mid=mid,caption=tasks[mid]['caption'],gt=item['gt'].round(4).tolist(),clips=clips))
                compact(receipt,row)
                times.append(time.monotonic()-start)
            group[mid]=row['metrics']
            count+=1
            if pos==0:
                compact(out/'review_index.json',dict(ids=ids[:idx]))
                if idx==32:
                    compact(out/'first32.json',report([group],ids[:32]))
            eta=round(np.mean(times[-24:])*(471-count)) if times else None
            progress=dict(job=job['id'],finished=count*3,total=1413,generated=count*2,planned_new=942,
                          status='running',eta_seconds=eta,updated=now().isoformat(timespec='seconds'))
            compact(out/'progress.json',progress)
            print(progress['updated'],job['id'],mid,f'{count*2}/942 new; ETA {eta}s',flush=True)
        groups.append(group)
        compact(out/job['id']/'summary.json',collect(plan,[group]))
        del model,diff,encoder,backbone
        torch.cuda.empty_cache()
    compact(out/'cells.json',groups)
    compact(out/'summary.json',collect(plan,groups))
    combine(plan)
    compact(out/'progress.json',dict(progress,status='completed',eta_seconds=0,updated=now().isoformat(timespec='seconds')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('draw',type=int,choices=[20261112,*DEVICES])
    draw=p.parse_args().draw
    out=OUT/str(draw)
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    if draw==20261112:
        original()
        combine(read(first.OUT/'shared'/'plan.json'))
    else:
        gpu=DEVICES[draw]
        assert os.environ['CUDA_VISIBLE_DEVICES']==gpu
        with open('/tmp/itm-b0-'+gpu+'.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (out/'progress.json').exists() and read(out/'progress.json')['status']=='completed':
                raise SystemExit(0)
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
            if gpu in apps.splitlines():
                raise RuntimeError('Physical GPU in use')
            compact(out/'progress.json',dict(status='loading',finished=0,total=1413,generated=0,planned_new=942,updated=now().isoformat(timespec='seconds')))
            try:
                run(draw,out)
            except Exception as exc:
                compact(out/'progress.json',dict(read(out/'progress.json'),status='failed',error=repr(exc)))
                raise
