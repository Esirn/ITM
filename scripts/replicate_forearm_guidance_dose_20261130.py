"""Verify the preselected half-strength contrast on the other 125 development sources."""
import argparse
import fcntl
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import run_forearm_guidance_dose_20261130 as pilot
from publication_head_full_metrics import retrieval_groups
from run_forearm_guidance_dose_20261130 import artifact, compact, factorial, prior, read, verify

OUT = prior.OUT.parent/'forearm-guidance-dose-rest125-20261130-v1'
METHODS = ('off','half','full')


def prepare():
    first = read(pilot.OUT/'plan.json')
    parent = read(verify(first['parent']))
    ids = parent['ids'][32:]
    assert len(set(ids)) == 125 and set(ids).isdisjoint(first['ids'])
    job = first['job']
    plan = dict(ids=ids, review_ids=ids[:32], job=job, methods=list(METHODS), views=list(pilot.VIEWS),
                primary_contrast='half minus full after identical terminal correction',
                outcomes=['relative_accel_rmse','matching','jerk'],retrieval=retrieval_groups(125),
                pilot=artifact(pilot.OUT/'plan.json'),runner=artifact(Path(__file__)),
                receipts={i:artifact(prior.OUT/'jobs'/job['id']/'records'/(i+'.json')) for i in ids})
    if (OUT/'plan.json').exists() and read(OUT/'plan.json') != plan:
        raise ValueError('Existing replication identity differs')
    compact(OUT/'plan.json',plan)


def publish(plan):
    ids = plan['ids']
    data = [read(OUT/'records'/(mid+'.json')) for mid in ids]
    embeddings = np.stack([np.load(OUT/'embeddings'/(mid+'.npy')) for mid in ids])
    text, gt = embeddings[:,0], embeddings[:,1]
    for v,view in enumerate(pilot.VIEWS):
        group = {mid:r['metrics'][view] for mid,r in zip(ids,data)}
        result = factorial.study.summary([group],ids,METHODS)
        result['generation'] = {}
        for i,m in enumerate(METHODS):
            motion = embeddings[:,2+len(METHODS)*v+i]
            matching,ranks = pilot.retrieval_scores(text,motion,plan['retrieval'])
            np.testing.assert_allclose(matching.mean(),result['means'][m]['matching'],atol=2e-5)
            result['generation'][m] = dict(FID=pilot.fid_low_rank(gt,motion),Matching=float(matching.mean()),R1=float((ranks==1).mean()))
        compact(OUT/view/'summary.json',result)


def run(gpu,plan):
    first = read(verify(plan['pilot']))
    for key in ('runner','evaluator','corrector','parent','publication','calibration'):
        verify(first[key])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pub,base,norm,mean,std,texts,cal = prior.assets()
    assert base['calibration'] == first['calibration']
    tasks = {r['motion_id']:r for r in pub['examples']}
    assert len({tasks[i]['source_group_id'] for i in first['ids']+plan['ids']})==157
    job = plan['job']
    refs = read(verify(job['references']))
    verify(job['checkpoint'])
    model,diffusion,encoder,_ = prior.load_model(pub,job,mean,std,'cuda:0')
    ev = factorial.evaluation(pub,mean,std)
    start = monotonic()
    ids = plan['ids'][gpu::2]
    for n,mid in enumerate(ids,1):
        task = tasks[mid]
        record = OUT/'records'/(mid+'.json')
        noise = refs[mid]['noise']
        if not record.exists():
            rows = {r['arm']:r for r in read(verify(plan['receipts'][mid]))}
            assert all((r['noise'],r['mid'],r['checkpoint'])==(noise,mid,job['checkpoint']) for r in rows.values())
            assert rows['paired']['source'] == refs[mid]['source']
            item = prior.read_item(task)
            y = prior.conditions(item,norm,task,texts[mid],'paired',encoder,'cuda:0')
            half = pilot.sample(model,diffusion,y,mid,.5,pub,job,noise)
            with np.load(verify(rows['off']['source'])) as z:
                off = z['normalized'].copy()
            with np.load(verify(rows['paired']['source'])) as z:
                full = z['normalized_humanml263'][0,:,0].T.copy()
            arms = dict(off=off,half=half,full=full)
            with np.load(verify(task['input'])) as z:
                text,gt = prior.co_embeddings(*ev[:2],[task],[z['motion']],ev[2],prior.Counter())
            embeds = [text[0],gt[0]]
            fb = factorial.study.timing.bilateral.CommonDifferentialFeedback(item,cal,mean,std,'cuda:0')
            metrics = {}
            review = mid in plan['review_ids']
            for view in pilot.VIEWS:
                values = arms if view=='raw' else {m:factorial.correct(f,fb) for m,f in arms.items()}
                metrics[view],clips,te,emb = factorial.measure(values,task,item,cal,ev,review=review)
                np.testing.assert_allclose(te,np.broadcast_to(text,te.shape),atol=2e-5,rtol=0)
                embeds.extend(emb)
                if review:
                    compact(OUT/view/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],gt=item['gt'].round(4).tolist(),metrics=metrics[view],motions=clips))
            for m,old in [('off','off'),('full','paired')]:
                for k in ('left_rmse','right_rmse','matching','jerk'):
                    np.testing.assert_allclose(metrics['raw'][m][k],rows[old]['metrics'][k],atol=2e-4,rtol=2e-5)
            features = OUT/'features'/(mid+'.npz')
            features.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(features,half=half)
            path = OUT/'embeddings'/(mid+'.npy')
            path.parent.mkdir(parents=True,exist_ok=True)
            np.save(path,np.stack(embeds))
            compact(record,dict(mid=mid,noise=noise,input=task['input'],features=artifact(features),metrics=metrics))
        else:
            row = read(record)
            assert (row['mid'],row['noise'],row['input'])==(mid,noise,task['input'])
            verify(row['features'])
        eta = round((monotonic()-start)*(len(ids)-n)/n)
        for view in pilot.VIEWS:
            compact(OUT/view/str(gpu)/'progress.json',dict(done=n,total=len(ids),eta_seconds=eta))
        print(prior.now().isoformat(timespec='seconds'),mid,f'{n}/{len(ids)} sources, ETA {eta}s',flush=True)
    with (OUT/'merge.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if all((OUT/'records'/(mid+'.json')).exists() for mid in plan['ids']):
            publish(plan)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','0','1'])
    action = p.parse_args().action
    if action=='prepare':
        prepare()
    else:
        gpu = int(action)
        plan = read(OUT/'plan.json')
        verify(plan['runner'])
        assert os.environ['CUDA_VISIBLE_DEVICES']==factorial.dev.GPU[gpu]
        with open('/tmp/itm-b0-'+factorial.dev.GPU[gpu]+'.lock','a') as lock, torch.inference_mode():
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(gpu,plan)
