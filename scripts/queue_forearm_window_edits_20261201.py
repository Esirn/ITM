"""Follow the native-text timing comparison with paired leg and conflict edits."""
import argparse
from datetime import datetime
import fcntl
import os
import shutil
import subprocess
from time import monotonic,sleep
import numpy as np
import torch

import run_forearm_half_grid_20261201 as source
import run_forearm_guidance_window_20261201 as sweep
from run_forearm_guidance_window_20261201 import METHODS, Window, artifact, compact, dose, factorial, prior, read, verify

OUT=sweep.OUT.parent/'forearm-window-edits-20261201-v1'
PROMPTS=source.PROMPTS


def prepare():
    grid=read(source.OUT/'plan.json')
    old=read(verify(grid['edit_plan']))
    assert len(old['jobs'])==9 and old['ids']==grid['edit_ids']
    plan=dict(ids=old['ids'],review_ids=old['ids'],jobs=old['jobs'],prompts=old['prompts'],deadline=grid['deadline'],
              runner=artifact(__file__),predecessor=artifact(sweep.OUT/'plan.json'),edit_grid=artifact(source.OUT/'plan.json'),
              methods=list(METHODS),primary='conflict minus squat wrist speed and squat minus straight knee angle',
              planned_new=1728)
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=plan:
        raise ValueError('Different frozen plan')
    compact(OUT/'plan.json',plan)


def publish(plan):
    ids=plan['ids']
    jobs=[j for j in plan['jobs'] if all((OUT/j['id']/f'gpu{g}.done').exists() for g in (0,1))]
    data=[{i:read(OUT/j['id']/'records'/(i+'.json'))['metrics'] for i in ids} for j in jobs]
    name='summary.json' if len(jobs)==9 else 'latest.json'
    for prompt in PROMPTS:
        report=factorial.study.summary([{i:g[i][prompt] for i in ids} for g in data],ids,METHODS)
        for m in METHODS:
            for k in ('knee_p90_deg','wrist_speed_m_s'):
                report['means'][m][k]=float(np.mean([g[i][prompt][m][k] for g in data for i in ids]))
        compact(OUT/prompt/name,report)
    contrasts={}
    for key,a,b,field in [('squat_minus_straight','squat','straight','knee_p90_deg'),
                          ('conflict_minus_squat_wrist','conflict','squat','wrist_speed_m_s'),
                          ('conflict_minus_squat_knee','conflict','squat','knee_p90_deg')]:
        by={m:np.mean([[g[i][a][m][field]-g[i][b][m][field] for i in ids] for g in data],axis=0) for m in METHODS}
        contrasts[key]={m:factorial.interval(v) for m,v in by.items()}
        contrasts[key]['late_minus_early']=factorial.interval(by['late']-by['early'])
    compact(OUT/name,dict(n=len(ids),cells=len(jobs),contrasts=contrasts))


def work(plan,gpu,deadline):
    ids=plan['ids'][gpu::2]
    pub,_,norm,mean,std,_,cal=prior.assets()
    ev=factorial.evaluation(pub,mean,std)
    tasks={t['motion_id']:t for t in pub['examples']}
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    fresh=done=0
    start=monotonic()
    for n,job in enumerate(plan['jobs']):
        root=OUT/job['id']
        model,diff,encoder,_=prior.load_model(pub,job,mean,std,'cuda:0')
        texts={p:model.encode_text([plan['prompts'][p]['caption']])[0,0].cpu().numpy() for p in PROMPTS}
        for mid in ids:
            path=root/'records'/(mid+'.json')
            if not path.exists():
                metrics={}
                old=read(factorial.edits.OUT/job['id']/'records'/(mid+'.json'))
                assert old['input']==tasks[mid]['input'] and old['checkpoint']==job['checkpoint']
                item=prior.read_item(tasks[mid])
                for p in PROMPTS:
                    if prior.now()>=deadline or shutil.disk_usage(OUT).free<800*1024**2:
                        raise RuntimeError('Window ended or disk below 800 MiB')
                    task=dict(tasks[mid],**plan['prompts'][p])
                    cached=read(source.OUT/'edit'/(job['id']+'-'+p)/'records'/(mid+'.json'))
                    assert (cached['noise'],cached['checkpoint'],cached['input'])==(old['noise'],job['checkpoint'],task['input'])
                    with np.load(verify(old['source'])) as z:
                        arms=dict(full=z['paired_'+p].copy())
                    with np.load(verify(cached['features'])) as z:
                        arms['half']=z['half'].copy()
                    y=prior.conditions(item,norm,task,texts[p],'paired',encoder,'cuda:0')
                    for m in ('early','late'):
                        guided=Window(model,m=='early').eval()
                        arms[m]=dose.sample(guided,diff,y,mid,1.,pub,job,old['noise'])
                        np.testing.assert_array_equal(torch.cat(guided.steps).cpu().numpy(),np.arange(999,-1,-1))
                    met,clips,_,_=factorial.measure(arms,task,item,cal,ev,review=n==0,knees=True)
                    for m in ('full','half'):
                        for k in ('matching','relative_accel_rmse','knee_p90_deg'):
                            np.testing.assert_allclose(met[m][k],cached['metrics'][m][k],atol=2e-4,rtol=1e-5)
                    if n==0:
                        compact(OUT/p/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],metrics=met,motions=clips,gt=item['gt'].round(4).tolist()))
                    metrics[p]=met
                compact(path,dict(mid=mid,checkpoint=job['checkpoint'],input=task['input'],noise=old['noise'],metrics=metrics))
                fresh+=6
            else:
                row=read(path)
                assert row['mid']==mid and row['checkpoint']==job['checkpoint'] and row['input']==tasks[mid]['input']
            done+=6
            eta=round((monotonic()-start)*(864-done)/max(fresh,1))
            status=dict(done=done,total=864,eta_seconds=eta,status='running',updated=prior.now().isoformat())
            compact(OUT/str(gpu)/'progress.json',status)
            print(status['updated'],job['id'],mid,f'{done}/864 ETA {eta}s',flush=True)
        with (OUT/'merge.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            compact(root/f'gpu{gpu}.done',dict(n=len(ids)))
            if (root/f'gpu{1-gpu}.done').exists():
                publish(plan)
    compact(OUT/str(gpu)/'progress.json',dict(status,status='completed',eta_seconds=0))


def queue(gpu):
    plan=read(OUT/'plan.json')
    verify(plan['runner'])
    base=read(verify(plan['predecessor']))
    verify(base['runner'])
    verify(plan['edit_grid'])
    uuid=factorial.dev.GPU[gpu]
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    deadline=datetime.fromisoformat(plan['deadline'])
    path=OUT/str(gpu)/'progress.json'
    compact(path,dict(status='waiting',done=0,total=864))
    try:
        while not (sweep.OUT/'completion.json').exists():
            if prior.now()>=deadline or any(read(sweep.OUT/'raw'/str(g)/'progress.json')['status']=='stopped' for g in (0,1)):
                raise RuntimeError('Window ended or predecessor stopped')
            sleep(15)
        receipt=read(sweep.OUT/'completion.json')
        assert receipt['new_samples']==4082 and receipt['records']==1413
        for f in receipt['reports']:
            verify(f)
        with open('/tmp/itm-b0-'+uuid+'.lock','a') as lock,torch.inference_mode():
            while prior.now()<deadline:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    sleep(15)
                    continue
                if uuid not in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines():
                    break
                fcntl.flock(lock,fcntl.LOCK_UN)
                sleep(15)
            else:
                raise RuntimeError('Authorized window ended')
            work(plan,gpu,deadline)
    except Exception as exc:
        compact(path,dict(read(path),status='stopped',error=repr(exc)))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','0','1'])
    action=parser.parse_args().action
    if action=='prepare':
        prepare()
    else:
        queue(int(action))
