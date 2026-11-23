"""One-shot successor to the head-feedback queue on physical GPU 1, local UTC+8."""
import argparse
from datetime import datetime, timedelta
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import torch

from imu_observation_metrics_20261103_v3 import PRIMARY_OPERATOR, reconstruct_acceleration
from itm.models.mdm_conditions import normalize_imu
from itm.models.mdm_correction import ROOT, artifact, array_sha, encode_control, read, verify
from itm.models.mdm_imu_control import make_text_imu_guidance_model
from itm.models.mdm_sampling import sample_addressed_ddpm
from itm.data.humanml_torch import recover_from_ric_torch
from publication_sensor_metrics import load_sensor_model, with_sensor_config
from run_mdm_correction_worker import batch_inputs
from run_patent_feedback_replication import BASE, GPU, OUT as HEAD, SEEDS, Counter
from run_publication_injection_full_v2 import co_embeddings
from run_publication_test_main import compact
from evaluate_head_semantics import load_evaluator

OUT = ROOT / 'outputs/itm_rework/analysis/patent-forearms-20261124-v1'
PUBLISHED = ROOT / 'docs/itm_rework/protocol/publication_sensors_full_20261020_v1/plan.json'
DRAWS = (20261112, 20261113, 20261114)
ARMS = ('paired', 'swapped', 'off')
ZONE = ZoneInfo('Asia/Singapore')
FALLBACK = datetime(2026, 11, 24, 1, tzinfo=ZONE)
KEYS = ('left_rmse','right_rmse','left_peak_s','right_peak_s','swap_left_rmse',
        'swap_right_rmse','jerk','matching')
TOTAL = 157 * len(SEEDS) * len(DRAWS) * len(ARMS)
NEW = TOTAL * 2 // 3


def now():
    return datetime.now(ZONE)


def status(**fields):
    fields['updated'] = now().isoformat(timespec='seconds')
    compact(OUT/'progress.json',fields)


def signals(item, norm, swap):
    order = [1,0,2,3,4,5] if swap else list(range(6))
    a = item['acceleration'][:,order]
    r = item['orientation'][:,order]
    return normalize_imu(a,r,norm)


def read_item(row):
    with np.load(verify(row['input'])) as z:
        return {k:z[k].copy() for k in ('imu','reference','acceleration','orientation','timestamps','gt')}


def conditions(item, norm, task, text, arm, encoder, device):
    enabled = arm != 'off'
    features = signals(item,norm,arm=='swapped')
    sample = with_sensor_config(dict(imu=features,reference=item['reference'],
        timestamps=item['timestamps'],text=task['caption'],
        motion=np.zeros((len(features),263),np.float32)), 'wrists')
    _, y = batch_inputs([sample],[dict(text_present=True,imu_present=enabled)],device)
    y['text_embed'] = torch.from_numpy(text[None,None]).to(device)
    with torch.inference_mode():
        y['imu_control'],y['imu_condition_present'] = encode_control(encoder,y,mode='none')
    assert bool(y['imu_condition_present'].item()) == enabled
    if not enabled:
        assert torch.count_nonzero(y['imu_control']).item() == 0
    del y['imu_reference']
    y.update(text_scale=2.5,imu_scale=1.,joint_scale=1.,imu_control_mode='none',
             backbone_bypass=torch.zeros(1,dtype=torch.bool,device=device))
    return y


def measurement(motion,item,cal):
    times=item['timestamps'].astype(float)
    metrics, curves = {}, {}
    for label,slot in [('left',0),('right',1)]:
        for swap in (False,True):
            target = 1-slot if swap else slot
            a = item['acceleration'][:,target]
            predicted,valid = reconstruct_acceleration(motion[:,18+slot], item['orientation'][:,target],
                times,cal['lever_m'][slot],PRIMARY_OPERATOR)
            delta = predicted[valid]-a[valid]
            key = ('swap_' if swap else '')+label
            metrics[key+'_rmse'] = float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
            sample_times = times[valid]
            obs,restored = (np.linalg.norm(v[valid],axis=1) for v in (a,predicted))
            metrics[key+'_peak_s'] = float(abs(sample_times[np.argmax(obs)]-sample_times[np.argmax(restored)]))
            if not swap:
                curves[label] = {'input':obs.round(3).tolist(),'prediction':restored.round(3).tolist(),
                                 'frames':np.flatnonzero(valid).tolist()}
    metrics['jerk'] = float(np.linalg.norm(np.diff(motion.astype(float),n=3,axis=0)*20**3,axis=-1).mean())
    return metrics,curves


def assets():
    pub,base=read(PUBLISHED),read(BASE)
    dataset=read(verify(pub['dataset']))
    mean,std=(np.load(verify(dataset[k])).astype(np.float32) for k in ('motion_mean','motion_std'))
    with np.load(verify(base['text_cache'])) as z:
        texts=dict(zip(z['ids'].tolist(),z['text'].copy()))
    return pub,base,dataset['normalization'],mean,std,texts,read(verify(base['calibration']))


def load_model(pub,job,mean,std,device):
    state=torch.load(verify(job['checkpoint']),map_location='cpu',weights_only=True)
    assert state['updates']==8000 and state['adapter_bias_frozen_zero']
    model,diff,_,encoder,original,_,backbone=load_sensor_model(
        SimpleNamespace(common=pub['common'],mean=mean,std=std),state,device,'wrists')
    model.eval()
    guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original).eval()
    return guided,diff,encoder.eval(),backbone


def prepare():
    if (OUT/'plan.json').exists():
        raise FileExistsError('Frozen plan already exists')
    pub,base,norm,mean,std,texts,cal=assets()
    tasks={r['motion_id']:r for r in pub['examples']}
    ids=base['main_ids']+sorted(set(tasks)-set(base['main_ids']))
    assert len(set(ids))==157 and len({r['source_group_id'] for r in tasks.values()})==157
    amplitude={}
    for mid in ids:
        item=read_item(tasks[mid])
        np.testing.assert_array_equal(signals(item,norm,False),item['imu'])
        assert len(item['gt'])==tasks[mid]['frames']
        np.testing.assert_allclose(np.diff(item['timestamps']),.05,rtol=0,atol=2e-6)
        v=item['acceleration'][3:-3,0]-item['acceleration'][3:-3,1]
        amplitude[mid]=float(np.sqrt((v**2).sum(axis=1).mean()))
    order=sorted(ids,key=lambda m:(-amplitude[m],m))
    jobs=[j for j in pub['jobs'] if j['arm']=='wrists']
    jobs=sorted(jobs,key=lambda j:(j['sampling_seed'],j['training_seed']))
    assert {(j['training_seed'],j['sampling_seed']) for j in jobs}=={(s,d) for s in SEEDS for d in DRAWS}
    for job in jobs:
        verify(job['checkpoint'])
        oldpath=Path(pub['analysis_directory'])/'passes'/(job['id']+'.json')
        old=read(oldpath)
        refs={}
        for r in old['rows']:
            mid=r['motion_id']
            assert r['checkpoint']==job['checkpoint'] and r['input']==tasks[mid]['input']
            assert (r['training_seed'],r['sampling_seed'])==(job['training_seed'],job['sampling_seed'])
            assert r['text_embedding_sha256']==array_sha(texts[mid][None,None])
            verify(r['source'])
            refs[mid]=dict(source=r['source'],noise=r['random_plans'][0]['random_plan_id'])
        assert set(refs)==set(ids)
        path=OUT/'refs'/(job['id']+'.json')
        compact(path,refs)
        job['references']=artifact(path)
    plan=dict(publication=artifact(PUBLISHED),sensor_assets=artifact(BASE),source=artifact(Path(__file__)),
              ids=ids,first32=ids[:32],asymmetric40=order[:40],asymmetry=amplitude,jobs=jobs,
              planned_new=NEW,total=TOTAL,calibration=base['calibration'],
              schedule='Start on successful head queue completion, or at/after 01:00 UTC+8 if predecessor exited; acquire physical GPU lock and check processes.',
              intervention='Swap raw left/right acceleration and orientation before destination-slot normalization; all arms scored on both fixed targets.')
    # Exercise the same encoder, CFG and diffusion forward on CPU while GPU 1 runs the predecessor.
    mid=ids[0]; item=read_item(tasks[mid])
    guided,diff,encoder,_=load_model(pub,jobs[0],mean,std,'cpu')
    for arm in ARMS:
        y=conditions(item,norm,tasks[mid],texts[mid],arm,encoder,'cpu')
        x=torch.zeros(1,263,1,len(item['gt']))
        with torch.inference_mode():
            posterior=diff.p_mean_variance(guided,x,torch.tensor([400]),clip_denoised=False,model_kwargs={'y':y})
        assert torch.isfinite(posterior['pred_xstart']).all()
    measurement(item['gt'],item,cal)
    evaluator,vec=load_evaluator(pub,torch.device('cpu'))
    means=[mean,std]+[np.load(verify(pub['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
    first=read(verify(jobs[0]['references']))[mid]
    with np.load(verify(first['source'])) as z:
        f=z['normalized_humanml263'][0,:,0].T
        pred=z['motion'][0]
    np.testing.assert_allclose(recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy(),pred,atol=2e-5,rtol=0)
    te,me=co_embeddings(evaluator,vec,[tasks[mid]],[f],means,Counter())
    assert np.isfinite(np.linalg.norm(te-me))
    compact(OUT/'plan.json',plan)
    status(status='prepared',finished=0,total=TOTAL,generated=0,planned_new=NEW,eta_seconds=None,
           message='CPU核验通过，等待调度')
    print(now(),'CPU preflight passed; 157 inputs, 1413 replay sources, three condition forwards',flush=True)


def aggregate(rows,ids):
    index={(r['mid'],r['arm']):r for r in rows}
    matched=[i for i in ids if all((i,a) in index for a in ARMS)]
    if not matched:return {'n':0}
    means={a:{k:float(np.mean([index[i,a]['metrics'][k] for i in matched])) for k in KEYS} for a in ARMS}
    deltas={}
    ix=np.random.default_rng(20261124).integers(len(matched),size=(5000,len(matched)))
    for k in KEYS:
        deltas[k]={}
        for comparator in ('swapped','off'):
            values=np.array([index[i,'paired']['metrics'][k]-index[i,comparator]['metrics'][k] for i in matched])
            deltas[k][comparator]=dict(mean=float(values.mean()),ci95=np.quantile(values[ix].mean(1),[.025,.975]).tolist())
    return dict(n=len(matched),means=means,paired_minus=deltas)


def run():
    plan=read(OUT/'plan.json')
    verify(plan['source']);verify(plan['publication']);verify(plan['sensor_assets'])
    assert os.environ['CUDA_VISIBLE_DEVICES']==GPU
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    pub,_,norm,mean,std,texts,cal=assets()
    tasks={r['motion_id']:r for r in pub['examples']}
    data={mid:read_item(tasks[mid]) for mid in plan['ids']}
    evaluator,vec=load_evaluator(pub,torch.device('cpu'))
    means=[mean,std]+[np.load(verify(pub['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
    count=generated=0
    speed=[]
    groups=[]
    for job in plan['jobs']:
        refs=read(verify(job['references']))
        name=job['id']; directory=OUT/'jobs'/name
        guided,diff,encoder,backbone=load_model(pub,job,mean,std,'cuda:0')
        show=job==plan['jobs'][0]
        rows=[]
        for idx,mid in enumerate(plan['ids'],1):
            if shutil.disk_usage(OUT).free<768*1024**2:raise OSError('Insufficient space for next source')
            task,item=tasks[mid],data[mid]
            receipt=directory/'records'/(mid+'.json')
            if receipt.exists():
                triplet=read(receipt)
                assert [r['arm'] for r in triplet]==list(ARMS)
                for row in triplet:
                    assert row['mid']==mid and row['noise']==refs[mid]['noise'] and row['checkpoint']==job['checkpoint']
                    verify(row['source'])
            else:
                triplet=[]; clips={}
                start=time.monotonic()
                for arm in ARMS:
                    if arm=='paired':
                        source=refs[mid]['source']
                        with np.load(verify(source)) as z:
                            f=z['normalized_humanml263'][0,:,0].T.copy();motion=z['motion'][0].copy()
                    else:
                        y=conditions(item,norm,task,texts[mid],arm,encoder,'cuda:0')
                        pred,random=sample_addressed_ddpm(guided,diff,y=y,lengths=y['lengths'],
                            case_ids=['publication-head-val-'+mid],sample_seed=job['sampling_seed'],
                            backbone_id=pub['common']['backbone']['sha256'])
                        assert random[0]['random_plan_id']==refs[mid]['noise']
                        f=pred[0,:,0].T.cpu().numpy();motion=backbone.decode_motion(pred)[0].detach().cpu().numpy()
                        fp=directory/'features'/arm/(mid+'.npz');fp.parent.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(fp,normalized=f);source=artifact(fp)
                    decoded=recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy()
                    np.testing.assert_allclose(decoded,motion,atol=2e-5,rtol=0)
                    met,curves=measurement(motion,item,cal)
                    te,me=co_embeddings(evaluator,vec,[task],[f],means,Counter())
                    met['matching']=float(np.linalg.norm(te-me))
                    triplet.append(dict(mid=mid,arm=arm,metrics=met,checkpoint=job['checkpoint'],source=source,noise=refs[mid]['noise']))
                    if show:clips[arm]=dict(motion=motion.round(4).tolist(),metrics=met,curves=curves)
                if show:
                    compact(OUT/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],clips=clips,gt=item['gt'].round(4).tolist()))
                compact(receipt,triplet)
                speed.append((time.monotonic()-start)/2)
            rows.extend(triplet);count+=3;generated+=2
            eta=round((NEW-generated)*float(np.mean(speed[-32:]))) if speed else None
            status(status='running',job=name,source=mid,job_sources=idx,finished=count,total=TOTAL,
                   generated=generated,planned_new=NEW,eta_seconds=eta,
                   eta_end=(now()+timedelta(seconds=eta)).isoformat(timespec='minutes') if eta is not None else None)
            print(now().isoformat(timespec='seconds'),name,mid,f'{idx}/157 sources',f'{count}/{TOTAL} outputs',f'{generated}/{NEW} GPU',f'ETA {eta}s',flush=True)
            if show:
                compact(OUT/'review_index.json',dict(ids=plan['ids'][:idx]))
                if idx==32:compact(OUT/'first32.json',aggregate(rows,plan['first32']))
        compact(directory/'summary.json',dict(all157=aggregate(rows,plan['ids']),asymmetric40=aggregate(rows,plan['asymmetric40'])))
        groups.append({(r['mid'],r['arm']):r['metrics'] for r in rows})
        del guided,diff,encoder,backbone
        torch.cuda.empty_cache()
    pooled=[dict(mid=i,arm=a,metrics={k:float(np.mean([g[i,a][k] for g in groups])) for k in KEYS}) for i in plan['ids'] for a in ARMS]
    compact(OUT/'summary.json',dict(all157=aggregate(pooled,plan['ids']),asymmetric40=aggregate(pooled,plan['asymmetric40']),
                                  training_seeds=SEEDS,sampling_seeds=DRAWS))
    status(status='completed',finished=TOTAL,total=TOTAL,generated=NEW,planned_new=NEW,eta_seconds=0)


def queue():
    plan=read(OUT/'plan.json');verify(plan['source'])
    with open(OUT/'scheduler.lock','a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'summary.json').exists() and read(OUT/'progress.json').get('status')=='completed':
            return
        with open('/tmp/itm-b0-'+GPU+'.lock','a') as lock:
            prior=None
            while True:
                head=read(HEAD/'progress.json') if (HEAD/'progress.json').exists() else {}
                ready=head.get('status')=='completed' or now()>=FALLBACK
                reason='等待上一批完成；01:00 起独立检查 GPU'
                if ready:
                    reason='等待物理 GPU 1 的实验锁'
                    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError: pass
                    else:
                        # Recheck external compute jobs after obtaining the cooperative lock.
                        proc=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],capture_output=True,text=True,timeout=15)
                        if proc.returncode==0 and not any(line.split(',')[0].strip()==GPU for line in proc.stdout.splitlines()):
                            break
                        reason='等待物理 GPU 1 释放，或等待设备查询恢复'
                        fcntl.flock(lock,fcntl.LOCK_UN)
                previous=read(OUT/'progress.json')
                status(**dict(previous,status='waiting',message=reason,predecessor_state=head.get('status'),
                    predecessor_finished=head.get('finished'),predecessor_eta_seconds=head.get('eta_seconds')))
                if reason!=prior:print(now(),reason,flush=True)
                prior=reason
                time.sleep(30)
            print(now(),'Starting forearm queue on',GPU,flush=True)
            status(status='loading',message='已获得物理 GPU 1，加载模型',finished=0,total=TOTAL,generated=0,planned_new=NEW,eta_seconds=None)
            try:run()
            except Exception as exc:
                previous=read(OUT/'progress.json')
                status(**dict(previous,status='failed',error=repr(exc)))
                raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('prepare','queue'))
    args=parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    (prepare if args.action=='prepare' else queue)()
