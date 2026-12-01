"""Second draw with cross-device replay and a two-draw source-paired report."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
from time import monotonic,sleep

import numpy as np
import torch

import replicate_forearm_support_20261202 as first
from run_arm_text_probe_20261201 import artifact,compact,dose,factorial,prior,read,verify

OUT=first.OUT.parent/'arm-support-replication-draw2-20261202-v1'


def prepare():
    parent=read(first.OUT/'plan.json')
    master=read(prior.OUT/'plan.json')
    job,=[j for j in master['jobs'] if j['training_seed']==20261012 and j['sampling_seed']==20261114]
    assert job['checkpoint']==parent['job']['checkpoint']
    manifest=dict(parent)
    manifest.update(job=job,parent=artifact(first.OUT/'plan.json'),source=artifact(Path(__file__)),gpu=factorial.dev.GPU[0],
                    first_replay=artifact(first.OUT/'records'/(parent['ids'][0]+'.json')),
                    replication='Run the same 29-source panel with a second draw. Before generation, replay first source at text-priority with the first draw on GPU 0. Compare both source-averaged outcomes against the exact matched-frequency mixture; report per-draw estimates. Added after first-draw sampling started.')
    path=OUT/'plan.json'
    if path.exists() and read(path)!=manifest:raise ValueError('Second-draw plan changed')
    compact(path,manifest)


def aggregate(plan,pooled):
    roots=[first.OUT,OUT] if pooled else [OUT]
    n=len(plan['ids'])
    rows=[];choice=[];hashes=set()
    for mid in plan['ids']:
        cases=[read(root/'records'/(mid+'.json')) for root in roots]
        if pooled:
            assert cases[0]['noise']!=cases[1]['noise'] and cases[0]['input']==cases[1]['input']
        x=[]
        for case in cases:
            assert case['chosen']==plan['choices'][mid]
            for m in first.MODES:
                ref=case['features'][m];verify(ref);hashes.add(ref['sha256'])
            x.append([[case['metrics'][m][k] for k in first.FIELDS] for m in first.MODES])
        rows.append(np.mean(x,axis=0));choice.append(first.MODES.index(case['chosen']))
    assert len(hashes)==n*len(first.MODES)*len(roots)
    vv=np.array(rows);idx=np.random.default_rng(20261202).integers(n,size=(5000,n))
    selected=vv[np.arange(n),choice];weights=np.eye(3)[choice]
    means=vv.mean(0);mixed=weights.mean(0)@means;boots=vv[idx].mean(1)
    mixed_boot=(weights[idx].mean(1)[:,:,None]*boots).sum(1)
    np.testing.assert_allclose(mixed,vv[:,choice].mean((0,1)),atol=1e-12)
    effects={}
    for name,ref,ds in [('fixed',means[1],boots[:,1]),('same_dose_mix',mixed,mixed_boot)]:
        delta=selected.mean(0)-ref;boot=selected[idx].mean(1)-ds
        effects[name]={k:first.support.stats_ci(delta[i],boot[:,i]) for i,k in enumerate(first.FIELDS)}
    table={**dict(zip(first.MODES,means)), 'selected':selected.mean(0),'same_dose_mix':mixed}
    contrasts=effects['same_dose_mix']
    summary=dict(n=n,draws=len(roots),features=len(hashes),counts=dict(zip(first.MODES,weights.sum(0).astype(int).tolist())),
        means={m:dict(zip(first.FIELDS,v.tolist())) for m,v in table.items()},effects=effects,
        both_gains=bool(contrasts['both_repeat']['ci95'][0]>0 and contrasts['mean_side_rmse']['ci95'][1]<0))
    if pooled:
        summary['per_draw']={str(read(root/'plan.json')['job']['sampling_seed']):read(root/'summary.json')['effects']['same_dose_mix'] for root in roots}
    compact(OUT/('pooled.json' if pooled else 'summary.json'),summary)


def run():
    plan=read(OUT/'plan.json')
    for key in ('parent','source','first_replay','measurement','sampler','support','models','publication','calibration'):verify(plan[key])
    parent=read(verify(plan['parent']))
    assert all(plan[k]==parent[k] for k in ('ids','choices','source_scores','methods','caption','primary'))
    assert os.environ['CUDA_VISIBLE_DEVICES']==plan['gpu']
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    free,total=torch.cuda.mem_get_info()
    if free<2600*1024**2:raise RuntimeError('Insufficient shared GPU memory')
    torch.cuda.set_per_process_memory_fraction(first.CAP_BYTES/total)
    pub,base,norm,mean,std,_,cal=prior.assets();assert base['calibration']==plan['calibration']
    tasks={r['motion_id']:r for r in pub['examples']}
    job=plan['job'];refs=read(verify(job['references']))
    model,diff,encoder,_=prior.load_model(pub,job,mean,std,'cuda:0')
    assert diff.num_timesteps==1000
    caption=plan['caption'];emb=model.encode_text([caption])[0,0].cpu().numpy()
    done=fresh=0;start=monotonic()
    for mid in plan['ids']:
        task=tasks[mid];obs=prior.read_item(task);noise=refs[mid]['noise']
        y=prior.conditions(obs,norm,dict(task,caption=caption),emb,'paired',encoder,'cuda:0')
        if mid==plan['ids'][0]:
            archived=read(verify(plan['first_replay']))
            assert archived['input']==task['input'] and archived['noise']!=noise
            with np.load(verify(archived['features']['text'])) as z:old=z['normalized']
            replay=dose.sample(model,diff,y,mid,.25,pub,parent['job'],archived['noise'])
            np.testing.assert_allclose(replay,old,atol=2e-4,rtol=1e-4)
            compact(OUT/'replay.json',dict(mid=mid,max_abs=float(np.max(np.abs(replay-old))),source=archived['features']['text']))
        files={};metrics={};motions={}
        for m,w in plan['methods'].items():
            path=OUT/'features'/mid/(m+'.npz')
            if path.exists():
                with np.load(path) as z:
                    assert (str(z['noise']),str(z['method']),str(z['caption']))==(noise,m,caption)
                    f=z['normalized']
            else:
                if shutil.disk_usage(OUT).free<500*1024**2:raise OSError('Output volume low')
                f=dose.sample(model,diff,y,mid,w,pub,job,noise)
                assert f.shape==(len(obs['gt']),263) and np.isfinite(f).all()
                path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,normalized=f,noise=noise,method=m,caption=caption);tmp.replace(path)
                fresh+=1
            motion,met=factorial.study.timing.evaluate(f,mean,std,obs,cal)
            met.update(first.priority.metrics.behavioral(motion));met['mean_side_rmse']=(met['left_rmse']+met['right_rmse'])/2
            metrics[m]={k:met[k] for k in first.FIELDS};motions[m]=motion.round(4).tolist();files[m]=artifact(path)
            done+=1
            if m==first.MODES[-1]:
                compact(OUT/'review'/(mid+'.json'),dict(mid=mid,caption=caption,metrics=metrics,gt=obs['gt'].round(4).tolist(),motions=motions))
                compact(OUT/'records'/(mid+'.json'),dict(mid=mid,noise=noise,input=task['input'],chosen=plan['choices'][mid],metrics=metrics,features=files))
            eta=round((monotonic()-start)*(87-done)/max(1,fresh))
            stat=dict(done=done,total=87,status='running',mid=mid,mode=m,eta_seconds=eta,
                      peak_allocated_mib=round(torch.cuda.max_memory_allocated()/1024**2,1),updated=prior.now().isoformat())
            compact(OUT/'progress.json',stat);print(stat['updated'],mid,m,f'{done}/87 ETA {eta}s',flush=True)
    aggregate(plan,False)
    compact(OUT/'progress.json',dict(stat,status='completed'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run','pool'])
    arg=parser.parse_args().action
    if arg=='prepare':prepare()
    elif arg=='pool':
        while not all((root/'summary.json').exists() for root in (first.OUT,OUT)):
            for root in (first.OUT,OUT):
                p=root/'progress.json'
                if p.exists() and read(p)['status']=='stopped':raise RuntimeError(read(p).get('error'))
            sleep(4)
        aggregate(read(OUT/'plan.json'),True)
    else:
        with open('/tmp/itm-b0-'+factorial.dev.GPU[0]+'.lock','a') as lock,torch.inference_mode():
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            p=OUT/'progress.json';compact(p,dict(done=0,total=87,status='loading',eta_seconds=None))
            try:run()
            except Exception as exc:compact(p,dict(read(p),status='stopped',error=repr(exc)));raise
