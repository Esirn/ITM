"""Paired validation probe of editable leg intent and potential arm-text conflict."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from itm.metrics.humanml_semantics import text_tokens
from run_test_forearm_feedback_20261126 import artifact, compact, dev, generate, read, verify

OUT = dev.OUT.parent/'patent-forearm-leg-edits-20261128-v1'
METHODS = ('off', 'paired', 'combined')
PROMPTS = {
    'straight': ('A person stands with both legs straight.', 'a/DET person/NOUN stand/VERB with/ADP both/DET leg/NOUN straight/ADJ'),
    'squat': ('A person squats down.', 'a/DET person/NOUN squat/VERB down/ADV'),
    'conflict': ('A person squats down while keeping both arms completely still.',
                 'a/DET person/NOUN squat/VERB down/ADV while/SCONJ keep/VERB both/DET arm/NOUN completely/ADV still/ADJ'),
}
FIELDS = ('knee_p90_deg','hip_height_p10_m','wrist_speed_m_s','left_rmse','right_rmse','relative_accel_rmse',
          'matching','squat_clause_matching','jerk')


def prepare():
    parent=read(dev.first.PRIOR/'plan.json')
    frozen=read(dev.OUT/'0'/'plan.json')
    verify(frozen['feedback']);verify(read(verify(frozen['original']))['feedback'])
    pub,base,*_=dev.assets()
    tasks={e['motion_id']:e for e in pub['examples']}
    ids=parent['first32']
    assert ids==parent['ids'][:32] and len({tasks[i]['source_group_id'] for i in ids})==32
    energy={}
    for mid in ids:
        a=dev.read_item(tasks[mid])['acceleration'][3:-3,:2].astype(float)
        energy[mid]=float(np.sqrt(np.mean(np.square(a).sum(-1))))
    prompts={}
    for tag,(caption,words) in PROMPTS.items():
        tokens,n,_=text_tokens(words)
        prompts[tag]=dict(caption=caption,tokens=tokens,caption_length=n)
    for j in parent['jobs']:
        verify(j['checkpoint']);verify(j['references'])
    plan=dict(ids=ids,jobs=parent['jobs'],prompts=prompts,methods=list(METHODS),runner=artifact(Path(__file__)),
              prior=artifact(dev.first.PRIOR/'plan.json'),frozen=artifact(dev.OUT/'0'/'plan.json'),calibration=base['calibration'],
              energy=energy,higher_motion=sorted(ids,key=lambda i:(-energy[i],i))[:16],planned_new=2592)
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=plan:
        raise ValueError('Plan changed')
    compact(OUT/'plan.json',plan)


def kinematics(p):
    p=np.asarray(p,dtype=np.float64)
    thigh=p[:,[1,2]]-p[:,[4,5]]
    shank=p[:,[7,8]]-p[:,[4,5]]
    product=np.linalg.norm(thigh,axis=-1)*np.linalg.norm(shank,axis=-1)
    if np.any(product<1e-8):
        raise ValueError('Degenerate leg segment')
    flex=180-np.rad2deg(np.arccos(np.clip((thigh*shank).sum(-1)/product,-1,1)))
    height=(p[:,[1,2],1]-p[:,[7,8],1]).mean(1)
    return dict(knee_p90_deg=float(np.quantile(flex.mean(1),.9)),hip_height_p10_m=float(np.quantile(height,.1)),
                wrist_speed_m_s=float(np.linalg.norm(np.diff(p[:,[20,21]],axis=0)*20,axis=-1).mean()))


def summary(groups,ids):
    def values(method,prompt):
        return np.array([[[g[i][method][prompt][k] for k in FIELDS] for i in ids] for g in groups]).mean(0)
    draws=np.random.default_rng(20261128).integers(len(ids),size=(5000,len(ids)))
    def effect(d):
        interval=np.quantile(d[draws].mean(1),[.025,.975],axis=0)
        return {k:dict(mean=float(d[:,n].mean()),ci95=interval[:,n].tolist()) for n,k in enumerate(FIELDS)}
    base={m:{p:values(m,p) for p in PROMPTS} for m in METHODS}
    return dict(sources=len(ids),cells=len(groups),means={m:{p:dict(zip(FIELDS,a.mean(0).tolist())) for p,a in s.items()} for m,s in base.items()},
                squat_minus_straight={m:effect(a['squat']-a['straight']) for m,a in base.items()},
                conflict_minus_squat={m:effect(a['conflict']-a['squat']) for m,a in base.items()},
                combined_minus_paired={p:effect(base['combined'][p]-base['paired'][p]) for p in PROMPTS},
                combined_minus_paired_in_squat_response=effect((base['combined']['squat']-base['combined']['straight'])-
                                                               (base['paired']['squat']-base['paired']['straight'])))


def publish(plan,job):
    with open(OUT/'merge.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        directory=OUT/job['id']
        files=[directory/'records'/(i+'.json') for i in plan['ids']]
        if all(p.exists() for p in files) and not (directory/'summary.json').exists():
            group={i:read(p)['metrics'] for i,p in zip(plan['ids'],files)}
            compact(directory/'metrics.json',group)
            compact(directory/'summary.json',summary([group],plan['ids']))
        if all((OUT/j['id']/'summary.json').exists() for j in plan['jobs']):
            groups=[read(OUT/j['id']/'metrics.json') for j in plan['jobs']]
            compact(OUT/'summary.json',dict(all32=summary(groups,plan['ids']),higher16=summary(groups,plan['higher_motion'])))


def run(gpu):
    plan=read(OUT/'plan.json')
    verify(plan['runner']);verify(plan['calibration'])
    frozen=read(verify(plan['frozen']))
    verify(frozen['feedback']);verify(read(verify(frozen['original']))['feedback'])
    pub,_,norm,mean,std,_,cal=dev.assets()
    tasks={r['motion_id']:r for r in pub['examples']}
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    evaluator,vec=dev.load_evaluator(pub,torch.device('cpu'))
    means=[mean,std]+[np.load(verify(pub['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
    times=[]
    done=0
    for job in plan['jobs']:
        directory=OUT/job['id']
        model,diff,encoder,backbone=dev.load_model(pub,job,mean,std,'cuda:0')
        with torch.no_grad():
            text={p:model.encode_text([s['caption']])[0,0].cpu().numpy() for p,s in plan['prompts'].items()}
        refs=read(verify(job['references']))
        for mid in plan['ids'][gpu::2]:
            receipt=directory/'records'/(mid+'.json')
            ref=refs[mid]['noise']
            if receipt.exists():
                row=read(receipt)
                assert (row['noise'],row['checkpoint'],row['input'])==(ref,job['checkpoint'],tasks[mid]['input'])
                verify(row['source'])
            else:
                if shutil.disk_usage(OUT).free<1024**3:
                    raise OSError('Less than 1 GiB free')
                start=time.monotonic()
                item=dev.read_item(tasks[mid])
                metrics,clips,features,traces={},{},{},{}
                for method in METHODS:
                    metrics[method],clips[method],traces[method]={},{},{}
                    for prompt,s in plan['prompts'].items():
                        task=dict(tasks[mid],**s)
                        y=dev.conditions(item,norm,task,text[prompt],'off' if method=='off' else 'paired',encoder,'cuda:0')
                        kwargs=dict(y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],
                                    sample_seed=job['sampling_seed'],backbone_id=pub['common']['backbone']['sha256'])
                        pred,noise,trace=generate('combined' if method=='combined' else 'paired',model,diff,kwargs,item,cal,mean,std)
                        if noise!=ref:
                            raise ValueError('Paired noise mismatch')
                        f=pred[0,:,0].T.cpu().numpy()
                        motion=backbone.decode_motion(pred)[0].detach().cpu().numpy()
                        np.testing.assert_allclose(dev.recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy(),motion,rtol=0,atol=2e-5)
                        met,_=dev.measurement(motion,item,cal)
                        met.update(kinematics(motion))
                        met['relative_accel_rmse']=dev.first.side_difference(motion,item,cal)
                        clause=dict(tasks[mid],**plan['prompts']['squat'])
                        te,me=dev.co_embeddings(evaluator,vec,[task,clause],[f,f],means,dev.Counter())
                        met['matching'],met['squat_clause_matching']=np.linalg.norm(te-me,axis=1).tolist()
                        metrics[method][prompt]={k:met[k] for k in FIELDS}
                        clips[method][prompt]=dict(metrics=metrics[method][prompt],motion=motion.round(4).tolist())
                        features[method+'_'+prompt]=f
                        traces[method][prompt]=trace
                fp=directory/'features'/(mid+'.npz')
                fp.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(fp,**features)
                compact(directory/'review'/(mid+'.json'),dict(mid=mid,original_caption=tasks[mid]['caption'],gt=item['gt'].round(4).tolist(),clips=clips))
                compact(receipt,dict(mid=mid,noise=ref,checkpoint=job['checkpoint'],input=tasks[mid]['input'],source=artifact(fp),metrics=metrics,traces=traces))
                times.append(time.monotonic()-start)
            done+=9
            eta=round(np.mean(times[-16:])*(1296-done)/9) if times else None
            progress=dict(status='running',generated=done,planned_new=1296,job=job['id'],mid=mid,eta_seconds=eta,updated=dev.now().isoformat(timespec='seconds'))
            compact(OUT/str(gpu)/'progress.json',progress)
            print(progress['updated'],job['id'],mid,f'{done}/1296 ETA {eta}s',flush=True)
        publish(plan,job)
        del model,diff,encoder,backbone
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
            compact(out/'progress.json',dict(status='loading',generated=0,planned_new=1296,updated=dev.now().isoformat(timespec='seconds')))
            try:
                run(i)
            except Exception as exc:
                compact(out/'progress.json',dict(read(out/'progress.json'),status='failed',error=repr(exc)))
                raise
