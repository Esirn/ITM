"""Explicit user priority, following two independent text-only behavioral checks."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic,sleep

import numpy as np
import torch

import arm_priority_metrics_20261201 as metrics
from run_arm_imu_pairing_20261201 import OUT as PREVIOUS
from run_arm_text_probe_20261201 import artifact,compact,dose,factorial,prior,read,verify

OUT = PREVIOUS.parent/'arm-priority-20261201-v1'
FIELDS = ('both_repeat','both_once','bilateral_peaks','bilateral_range','overhead_fraction','torso_wrist_speed',
          'mean_side_rmse','left_rmse','right_rmse','relative_accel_rmse','jerk','root_travel_m','knee_p90_deg')


def prepare():
    parent = read(prior.OUT/'plan.json')
    previous = read(PREVIOUS/'plan.json')
    jobs = [j for j in parent['jobs'] if j['training_seed']==previous['job']['training_seed']
            and j['sampling_seed'] in (20261113,20261114)]
    jobs.sort(key=lambda j:j['sampling_seed'])
    assert len(jobs)==2 and all(j['checkpoint']==previous['job']['checkpoint'] for j in jobs)
    ids = parent['ids'][96:128]
    pub = read(verify(parent['publication']))
    tasks = {row['motion_id']:row for row in pub['examples']}
    groups = {tasks[mid]['source_group_id'] for mid in ids}
    assert len(groups)==32 and groups.isdisjoint(tasks[mid]['source_group_id'] for mid in parent['ids'][:96])
    plan = dict(ids=ids,review_ids=ids,jobs=jobs,prompts=metrics.PROMPTS,methods=metrics.METHODS,
                families=metrics.FAMILIES,text_guidance=2.5,ddpm_steps=1000,terminal_feedback=False,
                baseline_outputs=256,conditional_outputs_per_passing_family=384,
                gate='For each family, text-only positive minus comparator has a source-paired 95% interval above zero, and both draw means are positive. Only passing families advance.',
                primary='Text-priority minus fixed in positive-minus-comparator behavioral contrast (larger better); demo-priority minus fixed on mean bilateral sensor error averaged over both prompts (smaller better). 5000 paired bootstrap replicates over the 32 sources after averaging both draws within each source.',
                behavioral='Count: minimum of the two wrist peak counts (8cm prominence and 0.30s spacing); height: fraction of frames both wrists are simultaneously above the head joint along torso up.',
                secondary='Absolute two-wrist count successes, wrist range, lower-body knee angle, root travel, global jerk. Angles and travel are descriptive for unconstrained lower body.',
                calibration=parent['calibration'],publication=parent['publication'],parent=artifact(prior.OUT/'plan.json'),
                previous=artifact(PREVIOUS/'plan.json'),runner=artifact(Path(__file__)),analysis=artifact(Path(metrics.__file__)),
                sampler=artifact(Path(dose.__file__)),measurement=artifact(Path(factorial.study.timing.__file__)))
    path = OUT/'plan.json'
    if path.exists() and read(path)!=readable(plan):
        raise ValueError('Frozen protocol differs')
    compact(path,plan)


def readable(value):
    import json
    return json.loads(json.dumps(value))


def record_path(seed,phase,mid):
    return OUT/str(seed)/'records'/phase/(mid+'.json')


def synchronize(plan,phase,name,build):
    path = OUT/name
    while not path.exists():
        with (OUT/'merge.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not path.exists() and all(record_path(j['sampling_seed'],phase,mid).exists()
                                        for mid in plan['ids'] for j in plan['jobs']):
                compact(path,build())
        if not path.exists():
            for gpu in (0,1):
                progress = OUT/str(gpu)/'progress.json'
                if progress.exists() and read(progress)['status']=='stopped':
                    raise RuntimeError('Sibling worker stopped')
            sleep(2)
    return read(path)


def run(gpu,plan):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pub,base,norm,mean,std,_,cal = prior.assets()
    assert base['calibration']==plan['calibration']
    job = plan['jobs'][gpu]
    seed = job['sampling_seed']
    refs = read(verify(job['references']))
    tasks = {r['motion_id']:r for r in pub['examples']}
    model,diff,encoder,_ = prior.load_model(pub,job,mean,std,'cuda:0')
    assert diff.num_timesteps==plan['ddpm_steps']
    embeds = {tag:model.encode_text([cap])[0,0].cpu().numpy() for tag,cap in plan['prompts'].items()}
    assert len({v.tobytes() for v in embeds.values()})==4
    directory = OUT/str(seed)
    progress_path = OUT/str(gpu)/'progress.json'
    start = monotonic()
    done = fresh = 0
    total = len(plan['ids'])*len(embeds)
    gates = {}
    for phase in ('base','priority'):
        methods = {'off':0.} if phase=='base' else plan['methods']
        tags = list(embeds) if phase=='base' else [t for family,(a,b,_) in metrics.FAMILIES.items()
                if gates[family]['passed'] for t in (a,b)]
        if phase=='priority':
            total += len(plan['ids'])*len(tags)*len(methods)
        for mid in plan['ids'] if tags else []:
            row, base_clips = {}, {}
            task = tasks[mid]
            obs = prior.read_item(task)
            noise = refs[mid]['noise']
            for tag in tags:
                caption = plan['prompts'][tag]
                values,clips = {},{}
                cond = prior.conditions(obs,norm,dict(task,caption=caption),embeds[tag],
                        'off' if phase=='base' else 'paired',encoder,'cuda:0')
                for method,strength in methods.items():
                    path = directory/'features'/mid/(tag+'_'+method+'.npz')
                    if path.exists():
                        with np.load(path) as z:
                            assert (str(z['noise']),str(z['caption']),str(z['method']))==(noise,caption,method)
                            f = z['normalized']
                    else:
                        if shutil.disk_usage(OUT).free<700*1024**2:
                            raise OSError('Insufficient storage')
                        f = dose.sample(model,diff,cond,mid,strength,pub,job,noise)
                        assert f.shape==(len(obs['gt']),263) and np.isfinite(f).all()
                        path.parent.mkdir(parents=True,exist_ok=True)
                        tmp=path.with_suffix('.tmp.npz')
                        np.savez_compressed(tmp,normalized=f,noise=noise,caption=caption,method=method)
                        tmp.replace(path)
                        fresh+=1
                    motion,sensed=factorial.study.timing.evaluate(f,mean,std,obs,cal)
                    met=dict(sensed,**metrics.behavioral(motion))
                    met['mean_side_rmse']=(met['left_rmse']+met['right_rmse'])/2
                    values[method]={k:met[k] for k in FIELDS}
                    assert np.isfinite(list(values[method].values())).all()
                    clips[method]=motion.round(4).tolist()
                    done+=1
                    status=dict(done=done,total=total,phase=phase,status='running',mid=mid,prompt=tag,method=method,
                                eta_seconds=round((monotonic()-start)*(total-done)/max(1,fresh)),updated=prior.now().isoformat())
                    compact(progress_path,status)
                    print(status['updated'],phase,mid,tag,method,f'{done}/{total}',f"ETA {status['eta_seconds']}s",flush=True)
                if phase=='base':
                    row[tag]=values['off']
                    base_clips[tag]=clips['off']
                else:
                    row[tag]=values
                    compact(directory/tag/'review'/(mid+'.json'),dict(mid=mid,caption=caption,motions=clips,
                            gt=obs['gt'].round(4).tolist(),metrics=values))
            if phase=='base':
                compact(directory/phase/'review'/(mid+'.json'),dict(mid=mid,caption='同一来源和噪声，四条纯文本指令',
                        gt=obs['gt'].round(4).tolist(),metrics=row,motions=base_clips))
            compact(record_path(seed,phase,mid),dict(mid=mid,input=task['input'],noise=noise,source_group=task['source_group_id'],metrics=row))
        if phase=='base':
            compact(progress_path,dict(status,status='waiting'))
            gates=synchronize(plan,'base','gate.json',lambda:metrics.gate(OUT,plan))
    if any(g['passed'] for g in gates.values()):
        synchronize(plan,'priority','summary.json',lambda:metrics.aggregate(OUT,plan,gates))
    else:
        synchronize(plan,'base','summary.json',lambda:metrics.aggregate(OUT,plan,gates))
    compact(progress_path,dict(status,status='completed',eta_seconds=0,total=total,done=done))


def worker(gpu):
    plan=read(OUT/'plan.json')
    for k in ('runner','analysis','parent','previous','publication','sampler','calibration','measurement'):
        verify(plan[k])
    uuid=factorial.dev.GPU[gpu]
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    with open('/tmp/itm-b0-'+uuid+'.lock','a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if uuid in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines():
            raise RuntimeError('GPU occupied')
        path=OUT/str(gpu)/'progress.json'
        compact(path,dict(done=0,total=128,status='loading',phase='base'))
        try:
            run(gpu,plan)
        except Exception as exc:
            compact(path,dict(read(path),status='stopped',error=repr(exc)))
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','0','1'])
    arg=p.parse_args().action
    if arg=='prepare': prepare()
    else: worker(int(arg))
