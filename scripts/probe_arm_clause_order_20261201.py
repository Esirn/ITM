"""Diagnostic for a failed text-only positive control: remove or transpose the leg clause."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic,sleep

import numpy as np
import torch

import run_arm_text_probe_20261201 as first
from run_arm_text_probe_20261201 import LEGS,FORMS,artifact,compact,dose,factorial,prior,read,verify

OUT=first.OUT.parent/'arm-clause-order-20261201-v1'
ARMS=('side','raise')


def texts():
    out={}
    for form in FORMS:
        for arm in ARMS:
            static=arm=='side'
            if form=='a':
                prefix='With both arms still at their sides' if static else 'While repeatedly raising and lowering both arms'
                out[f'alone_{form}_{arm}']='A person '+('keeps both arms still at their sides.' if static else 'repeatedly raises and lowers both arms.')
                bodies=['a person stands upright','a person squats down']
                caps=[prefix+', '+s+'.' for s in bodies]
            else:
                phrase='keeps both arms motionless at their sides' if static else 'lifts and lowers both arms several times'
                out[f'alone_{form}_{arm}']='Someone '+phrase+'.'
                caps=['Someone '+phrase+' and '+s+'.' for s in ('stands with straight legs','bends into a squat')]
            for leg,cap in zip(LEGS,caps): out[f'{leg}_{form}_{arm}']=cap
    return out


def prepare():
    parent=read(first.OUT/'plan.json')
    plan=dict(ids=parent['ids'],review_ids=parent['ids'],parent=artifact(first.OUT/'plan.json'),job=parent['job'],
              source=artifact(Path(__file__)),prompts=texts(),new_samples=384,
              trigger='Run only if the prespecified gate in the first completed probe fails.',
              primary='raise minus side wrist range and bilateral peak count: arm-only, then arm-first minus leg-first within posture and wording',
              leg_check='squat minus stand knee flexion at fixed arm request')
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=plan:raise ValueError('Plan changed')
    compact(OUT/'plan.json',plan)


def summarize(plan):
    ids=plan['ids']
    groups={i:read(OUT/'records'/(i+'.json'))['metrics'] for i in ids}
    old={i:read(first.OUT/'records'/(i+'.json'))['metrics'] for i in ids}
    def contrast(group,prefix,k):
        return np.array([group[i][prefix+'_raise'][k]-group[i][prefix+'_side'][k] for i in ids])
    effects={}
    for leg in ('alone',*LEGS):
        for form in FORMS:
            prefix=leg+'_'+form
            effect={}
            for k in ('bilateral_range','bilateral_peaks','both_repeat','torso_wrist_speed','wrist_height','knee_p90_deg'):
                delta=contrast(groups,prefix,k)
                effect[k]=factorial.interval(delta)
                if leg!='alone':effect['order_change_'+k]=factorial.interval(delta-contrast(old,prefix,k))
            effects[prefix]=effect
    knee={}
    for form in FORMS:
        for arm in ARMS:
            key=form+'_'+arm
            knee[key]=factorial.interval([g['squat_'+key]['knee_p90_deg']-g['stand_'+key]['knee_p90_deg'] for g in groups.values()])
    means={tag:{k:float(np.mean([g[tag][k] for g in groups.values()])) for k in groups[ids[0]][tag]} for tag in plan['prompts']}
    compact(OUT/'summary.json',dict(n=len(ids),means=means,effects=effects,knee=knee))


def run(plan,gpu):
    ids=plan['ids'][gpu::2]
    pub,_,norm,mean,std,_,_=prior.assets()
    job=plan['job']
    tasks={t['motion_id']:t for t in pub['examples']}
    refs=read(verify(job['references']))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    model,diff,encoder,_=prior.load_model(pub,job,mean,std,'cuda:0')
    embed={tag:model.encode_text([cap])[0,0].cpu().numpy() for tag,cap in plan['prompts'].items()}
    assert len({v.tobytes() for v in embed.values()})==12
    start=monotonic()
    done=fresh=0
    for mid in ids:
        task=tasks[mid];item=prior.read_item(task);metrics={}
        base=read(first.OUT/'records'/(mid+'.json'))
        assert (base['noise'],base['input'])==(refs[mid]['noise'],task['input'])
        for form in FORMS:
            for arm in ARMS:
                samples={}
                for leg in ('alone',*LEGS):
                    tag=f'{leg}_{form}_{arm}'
                    caption=plan['prompts'][tag]
                    path=OUT/'features'/mid/(tag+'.npz')
                    if not path.exists():
                        if shutil.disk_usage(OUT).free<700*1024**2:raise OSError('Less than 700 MiB free')
                        y=prior.conditions(item,norm,dict(task,caption=caption),embed[tag],'off',encoder,'cuda:0')
                        assert not y['imu_condition_present'].any() and not torch.count_nonzero(y['imu_control'])
                        f=dose.sample(model,diff,y,mid,1.,pub,job,base['noise'])
                        path.parent.mkdir(parents=True,exist_ok=True)
                        tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,normalized=f,caption=caption,noise=base['noise']);tmp.replace(path)
                        fresh+=1
                    else:
                        with np.load(path) as z:
                            assert str(z['caption'])==caption and str(z['noise'])==base['noise']
                            f=z['normalized']
                    motion=prior.recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy()
                    samples[leg]=motion.round(4).tolist()
                    metrics[tag]=first.kinematics(motion)
                    done+=1
                    eta=round((monotonic()-start)*(192-done)/max(1,fresh))
                    status=dict(done=done,total=192,eta_seconds=eta,status='running',updated=prior.now().isoformat())
                    compact(OUT/str(gpu)/'progress.json',status)
                    print(status['updated'],mid,tag,f'{done}/192 ETA {eta}s',flush=True)
                for leg in LEGS:
                    tag=f'{leg}_{form}_{arm}'
                    original=read(first.OUT/(leg+'_'+form)/'review'/(mid+'.json'))
                    compact(OUT/tag/'review'/(mid+'.json'),dict(mid=mid,caption=plan['prompts'][tag],gt=original['gt'],
                        motions=dict(alone=samples['alone'],first=samples[leg],last=original['motions'][arm]),
                        metrics=dict(alone=metrics[f'alone_{form}_{arm}'],first=metrics[tag],last=base['metrics'][tag])))
        compact(OUT/'records'/(mid+'.json'),dict(mid=mid,input=task['input'],noise=base['noise'],metrics=metrics))
    compact(OUT/str(gpu)/'progress.json',dict(status,status='completed',eta_seconds=0))
    with (OUT/'merge.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if all((OUT/'records'/(i+'.json')).exists() for i in plan['ids']):summarize(plan)


def queue(gpu):
    plan=read(OUT/'plan.json');verify(plan['source'])
    parent=read(verify(plan['parent']));verify(parent['source'])
    uuid=factorial.dev.GPU[gpu]
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
    progress=OUT/str(gpu)/'progress.json'
    compact(progress,dict(status='waiting',done=0,total=192))
    while not (first.OUT/'summary.json').exists():
        if any(read(first.OUT/str(g)/'progress.json')['status']=='stopped' for g in (0,1)):raise RuntimeError('Parent stopped')
        sleep(5)
    if read(first.OUT/'summary.json')['passed']:
        compact(progress,dict(status='skipped',reason='parent gate passed',done=0,total=0));return
    with open('/tmp/itm-b0-'+uuid+'.lock','a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        if uuid in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines():
            # A finished predecessor may still be releasing its CUDA context.
            sleep(5)
            if uuid in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines():raise RuntimeError('GPU occupied')
        run(plan,gpu)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','0','1']);action=p.parse_args().action
    if action=='prepare':prepare()
    else:
        try:queue(int(action))
        except Exception as exc:
            path=OUT/action/'progress.json'
            compact(path,dict(read(path) if path.exists() else {},status='stopped',error=repr(exc)))
            raise
