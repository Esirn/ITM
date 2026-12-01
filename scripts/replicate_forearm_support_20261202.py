"""Fixed, source-disjoint replication of the repeat-command dose policy on a shared GPU."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
import torch

import probe_forearm_support_20261202 as support
import run_arm_priority_20261201 as priority
from run_arm_text_probe_20261201 import artifact,compact,dose,factorial,prior,read,verify

OUT=support.OUT.parent/'arm-support-replication-20261202-v1'
MODES=support.MODES
FIELDS=('both_repeat','bilateral_peaks','mean_side_rmse','jerk','overhead_fraction','knee_p90_deg')
CAP_BYTES=1536*1024**2


def prepare():
    pilot=read(verify(read(support.OUT/'plan.json')['archive']))
    master=read(verify(pilot['parent']))
    pub=read(verify(pilot['publication']))
    rows={r['motion_id']:r for r in pub['examples']}
    ids=master['ids'][128:]
    assert len(ids)==29 and len({rows[i]['source_group_id'] for i in ids+master['ids'][:128]})==157
    job,=[j for j in master['jobs'] if j['training_seed']==20261012 and j['sampling_seed']==20261112]
    assert job['checkpoint']==pilot['jobs'][0]['checkpoint']
    s=read(support.OUT/'summary.json')
    val={r['mid']:r for r in read(verify(s['validation']))}
    assert all(val[i]['archive'] is None for i in ids)
    scores={i:val[i]['scores']['repeat'] for i in ids}
    choices={i:('text' if p<=.30 else 'demo' if p>=.70 else 'fixed') for i,p in scores.items()}
    plan=dict(ids=ids,review_ids=ids,methods=pilot['methods'],caption=pilot['prompts']['repeat'],job=job,
              primary='Paired gain over a source-independent mixture with the same three dose frequencies: repeat fraction must increase and mean bilateral sensor RMSE decrease, with both 95% source bootstrap intervals in the intended direction. Same estimation as pilot, 5000 draws.',
              source_scores=scores,choices=choices,publication=pilot['publication'],calibration=pilot['calibration'],
              support=artifact(support.OUT/'summary.json'),models=s['models'],source=artifact(Path(__file__)),
              measurement=artifact(Path(priority.metrics.__file__)),sampler=artifact(Path(dose.__file__)),
              gpu=factorial.dev.GPU[1],torch_allocator_limit_mib=1536,planned_outputs=87)
    path=OUT/'plan.json'
    if path.exists() and read(path)!=plan:raise ValueError('Frozen replication differs')
    compact(path,plan)


def summarize(plan):
    records=[read(OUT/'records'/(mid+'.json')) for mid in plan['ids']]
    vv=np.array([[[r['metrics'][m][f] for f in FIELDS] for m in MODES] for r in records])
    n=len(records)
    choice=np.array([MODES.index(plan['choices'][r['mid']]) for r in records])
    selected=vv[np.arange(n),choice]
    idx=np.random.default_rng(20261202).integers(n,size=(5000,n))
    weights=np.eye(3)[choice]
    means=vv.mean(0)
    mix=weights.mean(0)@means
    boot=vv[idx].mean(1)
    bmix=(weights[idx].mean(1)[:,:,None]*boot).sum(1)
    effects={}
    for mode,ref,reps in [('same_dose_mix',mix,bmix),('fixed',means[1],boot[:,1])]:
        ds=selected.mean(0)-ref
        bs=selected[idx].mean(1)-reps
        effects[mode]={f:support.stats_ci(ds[j],bs[:,j]) for j,f in enumerate(FIELDS)}
    rows=dict(zip(MODES,means))
    rows.update(selected=selected.mean(0),same_dose_mix=mix)
    both=effects['same_dose_mix']
    compact(OUT/'summary.json',dict(n=n,counts=dict(zip(MODES,weights.sum(0).astype(int).tolist())),
            means={m:dict(zip(FIELDS,v.tolist())) for m,v in rows.items()},effects=effects,
            both_gains=bool(both['both_repeat']['ci95'][0]>0 and both['mean_side_rmse']['ci95'][1]<0)))


def run():
    plan=read(OUT/'plan.json')
    for key in ('source','measurement','sampler','support','models','publication','calibration'):verify(plan[key])
    assert os.environ['CUDA_VISIBLE_DEVICES']==plan['gpu']
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    free,total=torch.cuda.mem_get_info()
    if free<2600*1024**2:raise RuntimeError('Insufficient free GPU memory for the shared inference run')
    torch.cuda.set_per_process_memory_fraction(CAP_BYTES/total)
    pub,base,norm,mean,std,_,cal=prior.assets()
    assert base['calibration']==plan['calibration']
    tasks={r['motion_id']:r for r in pub['examples']}
    job=plan['job']
    refs=read(verify(job['references']))
    model,diff,encoder,_=prior.load_model(pub,job,mean,std,'cuda:0')
    assert diff.num_timesteps==1000
    caption=plan['caption']
    embed=model.encode_text([caption])[0,0].cpu().numpy()
    start=monotonic();done=fresh=0
    for mid in plan['ids']:
        task=tasks[mid];obs=prior.read_item(task);noise=refs[mid]['noise']
        y=prior.conditions(obs,norm,dict(task,caption=caption),embed,'paired',encoder,'cuda:0')
        metrics={};motions={};files={}
        for mode,strength in plan['methods'].items():
            path=OUT/'features'/mid/(mode+'.npz')
            if path.exists():
                with np.load(path) as z:
                    assert (str(z['noise']),str(z['method']),str(z['caption']))==(noise,mode,caption)
                    f=z['normalized']
            else:
                if shutil.disk_usage(OUT).free<500*1024**2:raise OSError('Output volume low')
                f=dose.sample(model,diff,y,mid,strength,pub,job,noise)
                assert np.isfinite(f).all() and f.shape==(len(obs['gt']),263)
                path.parent.mkdir(parents=True,exist_ok=True)
                tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,normalized=f,noise=noise,method=mode,caption=caption);tmp.replace(path)
                fresh+=1
            motion,sensed=factorial.study.timing.evaluate(f,mean,std,obs,cal)
            values=dict(sensed,**priority.metrics.behavioral(motion))
            values['mean_side_rmse']=(values['left_rmse']+values['right_rmse'])/2
            metrics[mode]={k:values[k] for k in FIELDS};motions[mode]=motion.round(4).tolist()
            files[mode]=artifact(path)
            done+=1
            if mode==MODES[-1]:
                compact(OUT/'review'/(mid+'.json'),dict(mid=mid,caption=caption,metrics=metrics,
                        gt=obs['gt'].round(4).tolist(),motions=motions))
                compact(OUT/'records'/(mid+'.json'),dict(mid=mid,noise=noise,input=task['input'],
                        chosen=plan['choices'][mid],metrics=metrics,features=files))
            eta=round((monotonic()-start)*(87-done)/max(1,fresh))
            info=dict(done=done,total=87,status='running',mid=mid,mode=mode,eta_seconds=eta,
                      peak_allocated_mib=round(torch.cuda.max_memory_allocated()/1024**2,1),updated=prior.now().isoformat())
            compact(OUT/'progress.json',info);print(info['updated'],mid,mode,f'{done}/87 ETA {eta}s',flush=True)
    summarize(plan)
    compact(OUT/'progress.json',dict(info,status='completed'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);arg=p.parse_args().action
    if arg=='prepare':prepare()
    else:
        with open('/tmp/itm-b0-'+factorial.dev.GPU[1]+'.lock','a') as lock,torch.inference_mode():
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            progress=OUT/'progress.json'
            compact(progress,dict(done=0,total=87,status='loading',eta_seconds=None))
            try:run()
            except Exception as exc:
                compact(progress,dict(read(progress),status='stopped',error=repr(exc)))
                raise
