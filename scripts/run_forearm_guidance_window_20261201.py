"""Development-only comparison of early, late, constant-half and full IMU guidance."""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic

import numpy as np
import torch

import replicate_forearm_guidance_dose_20261130 as rest
from run_forearm_guidance_dose_20261130 import artifact, compact, factorial, prior, read, verify
import run_forearm_guidance_dose_20261130 as dose

OUT = prior.OUT.parent/'forearm-guidance-window-20261201-v1'
METHODS = ('full','half','early','late')


class Window(torch.nn.Module):
    def __init__(self, guided, early):
        super().__init__()
        self.guided = guided
        self.njoints, self.nfeats = guided.njoints, guided.nfeats
        self.early = early
        self.steps = []

    def forward(self, x, t, y):
        self.steps.append(t.detach())
        scale = (t >= 500 if self.early else t < 500).to(x.dtype)
        return self.guided(x,t,y=dict(y,imu_scale=scale,joint_scale=scale))


def prepare():
    base = read(prior.OUT/'plan.json')
    half = read(dose.OUT/'plan.json')
    ids = base['ids']
    assert base['jobs'][0]==half['job'] and base['first32']==ids[:32]
    published = read(verify(base['publication']))
    assert len({r['source_group_id'] for r in published['examples']})==len(ids)==157
    halves = {}
    for i,mid in enumerate(ids):
        root = dose.OUT if i<32 else rest.OUT
        row = read(root/'records'/(mid+'.json'))
        halves[mid] = row['features']
        verify(halves[mid])
    plan = dict(ids=ids,review_ids=ids[:32],jobs=base['jobs'],parent=artifact(prior.OUT/'plan.json'),
                first_half=halves,runner=artifact(Path(__file__)),publication=base['publication'],
                calibration=base['calibration'],measurement=artifact(Path(factorial.__file__)),
                corrector=read(factorial.OUT/'plan.json')['corrector'],methods=list(METHODS),
                primary='late minus early, raw relative acceleration RMSE and Matching',
                secondary='compare against constant 0.5; repeat after identical terminal correction',
                cutoff=500,deadline=read(prior.OUT.parent/'forearm-half-grid-20261201-v1/plan.json')['deadline'],
                new_samples=4082)
    assert plan['new_samples']==157*(3*9-1)
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=plan:
        raise ValueError('Existing protocol differs')
    compact(OUT/'plan.json',plan)


def aggregate(plan):
    ids=plan['ids']
    pub=read(verify(plan['publication']))
    order=[t['motion_id'] for t in pub['examples']]
    parts=[OUT/j['id'] for j in plan['jobs'] if all((OUT/j['id']/f'gpu{k}.done').exists() for k in (0,1))]
    for v,view in enumerate(('raw','feedback')):
        groups,pops=[],[]
        for part in parts:
            pop_path=part/(view+'-population.json')
            data={i:read(part/'records'/(i+'.json'))['metrics'][view] for i in ids}
            groups.append(data)
            if not pop_path.exists():
                emb=np.stack([np.load(part/'embeddings'/(i+'.npy')) for i in order])
                pop={}
                for j,m in enumerate(METHODS):
                    generated=emb[:,2+4*v+j]
                    match,ranks=dose.retrieval_scores(emb[:,0],generated,pub['retrieval']['groups'])
                    np.testing.assert_allclose(match,[data[i][m]['matching'] for i in order],atol=2e-5,rtol=0)
                    pop[m]=dict(FID=dose.fid_low_rank(emb[:,1],generated),Matching=float(match.mean()),R1=float((ranks==1).mean()))
                compact(pop_path,pop)
            pops.append(read(pop_path))
        summary=factorial.study.summary(groups,ids,METHODS)
        summary['generation']={m:{k:float(np.mean([p[m][k] for p in pops])) for k in pops[0][m]} for m in METHODS}
        summary['cells']=[p.name for p in parts]
        compact(OUT/view/('summary.json' if len(parts)==9 else 'latest.json'),summary)
    if len(parts)==9:
        compact(OUT/'completion.json',dict(new_samples=4082,records=157*9,completed=prior.now().isoformat(),
                            reports=[artifact(OUT/view/'summary.json') for view in ('raw','feedback')]))


def run(gpu,plan):
    for key in ('runner','publication','corrector','measurement','parent'):
        verify(plan[key])
    pub,base,norm,mean,std,texts,cal=prior.assets()
    assert base['calibration']==plan['calibration']
    tasks={r['motion_id']:r for r in pub['examples']}
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    ev=factorial.evaluation(pub,mean,std)
    ids=plan['ids'][gpu::2]
    total=len(ids)*26
    done=fresh=0
    start=monotonic()
    deadline=datetime.fromisoformat(plan['deadline'])
    for n,job in enumerate(plan['jobs']):
        root=OUT/job['id']
        model,diff,encoder,_=prior.load_model(pub,job,mean,std,'cuda:0')
        assert diff.num_timesteps==1000
        refs=read(verify(job['references']))
        for mid in ids:
            path=root/'records'/(mid+'.json')
            task=tasks[mid]
            reference=refs[mid]
            if path.exists():
                row=read(path)
                assert (row['input'],row['noise'],row['checkpoint'])==(task['input'],reference['noise'],job['checkpoint'])
                verify(row['features'])
            else:
                if prior.now()>=deadline or shutil.disk_usage(OUT).free<800*1024**2:
                    raise RuntimeError('Window ended or disk below 800 MiB; receipts retained')
                item=prior.read_item(task)
                y=prior.conditions(item,norm,task,texts[mid],'paired',encoder,'cuda:0')
                def sample(guided, strength):
                    return dose.sample(guided,diff,y,mid,strength,pub,job,reference['noise'])
                with np.load(verify(reference['source'])) as z:
                    full=z['normalized_humanml263'][0,:,0].T.copy()
                if n==0:
                    with np.load(verify(plan['first_half'][mid])) as z:
                        half=z['half'].copy()
                else:
                    half=sample(model,.5)
                arms=dict(full=full,half=half)
                for m in ('early','late'):
                    guided=Window(model,m=='early').eval()
                    arms[m]=sample(guided,1.)
                    np.testing.assert_array_equal(torch.cat(guided.steps).cpu().numpy(),np.arange(999,-1,-1))
                features=root/'features'/(mid+'.npz')
                features.parent.mkdir(parents=True,exist_ok=True)
                saved=['early','late'] if n==0 else ['half','early','late']
                np.savez_compressed(features,**{m:arms[m] for m in saved})
                fb=factorial.study.timing.bilateral.CommonDifferentialFeedback(item,cal,mean,std,'cuda:0')
                with np.load(verify(task['input'])) as z:
                    te,gt=prior.co_embeddings(*ev[:2],[task],[z['motion']],ev[2],prior.Counter())
                embeds=[te[0],gt[0]]
                metrics={}
                for view in ('raw','feedback'):
                    variants=arms if view=='raw' else {m:factorial.correct(f,fb) for m,f in arms.items()}
                    preview=n==0 and mid in plan['review_ids']
                    metrics[view],clips,text,emb=factorial.measure(variants,task,item,cal,ev,review=preview)
                    np.testing.assert_allclose(text,np.broadcast_to(te,text.shape),atol=2e-5,rtol=0)
                    embeds.extend(emb)
                    if preview:
                        compact(OUT/view/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],metrics=metrics[view],
                                gt=item['gt'].round(4).tolist(),motions=clips))
                embfile=root/'embeddings'/(mid+'.npy')
                embfile.parent.mkdir(parents=True,exist_ok=True)
                np.save(embfile,np.stack(embeds))
                compact(path,dict(mid=mid,noise=reference['noise'],input=task['input'],checkpoint=job['checkpoint'],
                                    features=artifact(features),metrics=metrics))
                fresh+=len(saved)
            done+=2 if n==0 else 3
            eta=round((monotonic()-start)*(total-done)/max(1,fresh))
            status=dict(done=done,total=total,eta_seconds=eta,cell=job['id'],mid=mid,status='running',updated=prior.now().isoformat())
            for view in ('raw','feedback'):
                compact(OUT/view/str(gpu)/'progress.json',status)
            print(status['updated'],job['id'],mid,f'{done}/{total} ETA {eta}s',flush=True)
            if n==0 and mid in plan['review_ids'][-2:]:
                with (OUT/'aggregate.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    if all((root/'records'/(i+'.json')).exists() for i in plan['review_ids']):
                        for view in ('raw','feedback'):
                            g={i:read(root/'records'/(i+'.json'))['metrics'][view] for i in plan['review_ids']}
                            compact(OUT/view/'first32.json',factorial.study.summary([g],plan['review_ids'],METHODS))
        with (OUT/'aggregate.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            compact(root/f'gpu{gpu}.done',dict(n=len(ids)))
            if (root/f'gpu{1-gpu}.done').exists():
                aggregate(plan)
    for view in ('raw','feedback'):
        compact(OUT/view/str(gpu)/'progress.json',dict(status,status='completed',eta_seconds=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','0','1'])
    action=parser.parse_args().action
    if action=='prepare':
        prepare()
    else:
        gpu=int(action)
        uuid=factorial.dev.GPU[gpu]
        assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
        with open('/tmp/itm-b0-'+uuid+'.lock','a') as lock,torch.inference_mode():
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if uuid in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines():
                raise RuntimeError('GPU already in use')
            try:
                run(gpu,read(OUT/'plan.json'))
            except Exception as exc:
                for view in ('raw','feedback'):
                    path=OUT/view/str(gpu)/'progress.json'
                    compact(path,dict(read(path) if path.exists() else {},status='stopped',error=repr(exc)))
                raise
