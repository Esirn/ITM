"""Source-paired arm/leg prompt comprehension with IMU disabled."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic

import numpy as np
import torch
from scipy.signal import find_peaks

import run_forearm_guidance_dose_20261130 as dose
from run_forearm_guidance_dose_20261130 import artifact, compact, factorial, prior, read, verify

OUT = prior.OUT.parent/'arm-text-probe-20261201-v1'
LEGS = ('stand','squat')
ARMS = ('free','side','raise')
FORMS = ('a','b')
FPS = 20


def prompts():
    stems = {'a':['A person stands upright','A person squats down'],
             'b':['Someone stands with straight legs','Someone bends into a squat']}
    endings = {'a':['',' with both arms still at their sides',' while repeatedly raising and lowering both arms'],
               'b':['',' and keeps both arms motionless at their sides',' and lifts and lowers both arms several times']}
    return {f'{leg}_{form}_{arm}':stems[form][i]+endings[form][j]+'.' for i,leg in enumerate(LEGS)
            for form in FORMS for j,arm in enumerate(ARMS)}


def prepare():
    parent=read(prior.OUT/'plan.json')
    pub=read(verify(parent['publication']))
    ids=parent['ids'][32:64]
    assert len(set(ids))==32 and not set(ids).intersection(parent['first32'])
    tasks={t['motion_id']:t for t in pub['examples']}
    assert len({tasks[i]['source_group_id'] for i in ids})==32
    job,=[j for j in parent['jobs'] if j['training_seed']==20261012 and j['sampling_seed']==20261112]
    plan=dict(ids=ids,review_ids=ids,job=job,prompts=prompts(),source=artifact(Path(__file__)),parent=artifact(prior.OUT/'plan.json'),
              fps=FPS,prominence_m=.08,min_peak_spacing_s=.30,planned=384,
              gate='Raise vs side: positive lower paired 95% bounds for bilateral vertical range and peak count in both postures and wordings. Squat vs stand knee angle must increase for each arm and wording. Separately test each clause against unspecified arms.')
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=plan:
        raise ValueError('Plan identity changed')
    compact(OUT/'plan.json',plan)


def kinematics(motion):
    p=motion.astype(np.float64)
    def unit(v):
        norm=np.linalg.norm(v,axis=-1,keepdims=True)
        if np.min(norm)<1e-6: raise ValueError('Degenerate torso basis')
        return v/norm
    up=unit(p[:,12]-p[:,0])
    shoulder=p[:,17]-p[:,16]
    lateral=unit(shoulder-(shoulder*up).sum(-1,keepdims=True)*up)
    axes=np.stack([lateral,up,np.cross(lateral,up)],axis=-1)
    wrist=np.einsum('tjc,tck->tjk',p[:,[20,21]]-p[:,9,None],axes)
    h=wrist[:,:,1]
    peaks=[len(find_peaks(side,prominence=.08,distance=6)[0]) for side in h.T]
    return dict(knee_p90_deg=factorial.edits.kinematics(p)['knee_p90_deg'],
                torso_wrist_speed=float(FPS*np.linalg.norm(np.diff(wrist,axis=0),axis=-1).mean()),
                wrist_height=float(h.mean()),bilateral_range=float(np.min(np.quantile(h,.9,axis=0)-np.quantile(h,.1,axis=0))),
                bilateral_peaks=int(min(peaks)),both_repeat=int(min(peaks)>=2))


def summarize(plan):
    rows={i:read(OUT/'records'/(i+'.json'))['metrics'] for i in plan['ids']}
    means={tag:{k:float(np.mean([r[tag][k] for r in rows.values()])) for k in next(iter(rows.values()))[tag]} for tag in plan['prompts']}
    def contrast(a,b):
        return {k:factorial.interval([r[a][k]-r[b][k] for r in rows.values()]) for k in means[a]}
    effects={}
    passed=True
    for leg in LEGS:
        for form in FORMS:
            prefix=f'{leg}_{form}_'
            for arm,comp in [('raise','side'),('side','free'),('raise','free')]:
                effects[prefix+arm+'_minus_'+comp]=contrast(prefix+arm,prefix+comp)
            v=effects[prefix+'raise_minus_side']
            passed &= all(v[k]['ci95'][0]>0 for k in ('bilateral_range','bilateral_peaks'))
    for form in FORMS:
        for arm in ARMS:
            tag=f'{form}_{arm}'
            v=contrast('squat_'+tag,'stand_'+tag)
            effects['squat_minus_stand_'+tag]=v
            passed &= v['knee_p90_deg']['ci95'][0]>0
    compact(OUT/'summary.json',dict(n=len(rows),means=means,effects=effects,passed=bool(passed)))


def run(plan,gpu):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    pub,_,norm,mean,std,_,_=prior.assets()
    tasks={t['motion_id']:t for t in pub['examples']}
    job=plan['job']
    refs=read(verify(job['references']))
    model,diff,encoder,_=prior.load_model(pub,job,mean,std,'cuda:0')
    texts={t:model.encode_text([cap])[0,0].cpu().numpy() for t,cap in plan['prompts'].items()}
    assert len({v.tobytes() for v in texts.values()})==12
    ids=plan['ids'][gpu::2]
    done=fresh=0
    start=monotonic()
    for mid in ids:
        task=tasks[mid]
        item=prior.read_item(task)
        metrics={}
        for leg in LEGS:
            for form in FORMS:
                clips={}
                for arm in ARMS:
                    tag=f'{leg}_{form}_{arm}'
                    fp=OUT/'features'/mid/(tag+'.npz')
                    caption=plan['prompts'][tag]
                    if not fp.exists():
                        if shutil.disk_usage(OUT).free<700*1024**2: raise OSError('Insufficient space')
                        y=prior.conditions(item,norm,dict(task,caption=caption),texts[tag],'off',encoder,'cuda:0')
                        assert not y['imu_condition_present'].any() and not torch.count_nonzero(y['imu_control'])
                        f=dose.sample(model,diff,y,mid,1.,pub,job,refs[mid]['noise'])
                        fp.parent.mkdir(parents=True,exist_ok=True)
                        tmp=fp.with_suffix('.tmp.npz')
                        np.savez_compressed(tmp,normalized=f,noise=refs[mid]['noise'],caption=caption)
                        tmp.replace(fp)
                        fresh+=1
                    else:
                        with np.load(fp) as z:
                            assert str(z['noise'])==refs[mid]['noise'] and str(z['caption'])==caption
                            f=z['normalized']
                    motion=prior.recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy()
                    metrics[tag]=kinematics(motion)
                    clips[arm]=motion.round(4).tolist()
                    done+=1
                    eta=round((monotonic()-start)*(192-done)/max(fresh,1))
                    status=dict(done=done,total=192,eta_seconds=eta,status='running',mid=mid,prompt=tag,updated=prior.now().isoformat())
                    compact(OUT/str(gpu)/'progress.json',status)
                    print(status['updated'],mid,tag,f'{done}/192 ETA {eta}s',flush=True)
                compact(OUT/(leg+'_'+form)/'review'/(mid+'.json'),dict(mid=mid,caption=plan['prompts'][leg+'_'+form+'_free'],
                        gt=item['gt'].round(4).tolist(),motions=clips,metrics={a:metrics[leg+'_'+form+'_'+a] for a in ARMS}))
        compact(OUT/'records'/(mid+'.json'),dict(mid=mid,input=task['input'],noise=refs[mid]['noise'],metrics=metrics))
    compact(OUT/str(gpu)/'progress.json',dict(status,status='completed',eta_seconds=0))
    with (OUT/'merge.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if all((OUT/'records'/(i+'.json')).exists() for i in plan['ids']): summarize(plan)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','0','1'])
    action=parser.parse_args().action
    if action=='prepare': prepare()
    else:
        gpu=int(action)
        uuid=factorial.dev.GPU[gpu]
        assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
        plan=read(OUT/'plan.json')
        verify(plan['source']);verify(plan['parent'])
        with open('/tmp/itm-b0-'+uuid+'.lock','a') as lock,torch.inference_mode():
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if uuid in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines(): raise RuntimeError('GPU occupied')
            try: run(plan,gpu)
            except Exception as exc:
                path=OUT/str(gpu)/'progress.json'
                compact(path,dict(read(path) if path.exists() else {},status='stopped',error=repr(exc)))
                raise
