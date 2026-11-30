"""Validation dose response of factorized IMU guidance, with identical terminal feedback."""
import argparse
import fcntl
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import run_forearm_injection_factorial_20261130 as factorial
import run_patent_forearm_overnight as prior
from publication_head_full_metrics import fid_low_rank, retrieval_scores

OUT = prior.OUT.parent / 'forearm-guidance-dose-20261130-v1'
DOSES = {'off': 0., 'quarter': .25, 'half': .5, 'full': 1.}
VIEWS = ('raw', 'feedback')
read, verify, compact, artifact = prior.read, prior.verify, prior.compact, prior.artifact


def prepare():
    parent = read(prior.OUT / 'plan.json')
    ids = parent['first32']
    job, = [j for j in parent['jobs'] if (j['training_seed'], j['sampling_seed']) == (20261012, 20261112)]
    rows = prior.OUT / 'jobs' / job['id'] / 'records'
    plan = dict(ids=ids, review_ids=ids, job=job, dose=DOSES, views=list(VIEWS),
                primary='relative_accel_rmse', secondary=['jerk', 'matching', 'population metrics descriptive at n=32'],
                contrast='half versus full, paired across sources', parent=artifact(prior.OUT/'plan.json'),
                receipts={mid:artifact(rows/(mid+'.json')) for mid in ids}, publication=parent['publication'],
                calibration=parent['calibration'], runner=artifact(Path(__file__)),
                evaluator=artifact(Path(factorial.__file__)), corrector=artifact(Path(factorial.study.__file__).with_name('run_forearm_feedback_clock_20261130.py')))
    assert len(set(ids)) == 32 and parent['ids'][:32] == ids
    if (OUT/'plan.json').exists() and read(OUT/'plan.json') != plan:
        raise ValueError('Frozen dose protocol differs')
    compact(OUT/'plan.json', plan)


def sample(model, diffusion, y, mid, strength, pub, job, noise):
    y = dict(y, imu_scale=strength, joint_scale=strength)
    value, addresses = prior.sample_addressed_ddpm(model, diffusion, y=y, lengths=y['lengths'],
                    case_ids=['publication-head-val-'+mid], sample_seed=job['sampling_seed'],
                    backbone_id=pub['common']['backbone']['sha256'])
    assert addresses[0]['random_plan_id'] == noise
    return value[0,:,0].T.cpu().numpy().copy()


def aggregate(plan):
    ids = plan['ids']
    records = [read(OUT/'records'/(mid+'.json')) for mid in ids]
    embeddings = np.stack([np.load(OUT/'embeddings'/(mid+'.npy')) for mid in ids])
    text, gt = embeddings[:,0], embeddings[:,1]
    for v, view in enumerate(VIEWS):
        group = {mid:r['metrics'][view] for mid,r in zip(ids,records)}
        result = factorial.study.summary([group], ids, tuple(DOSES))
        result['generation'] = {}
        for i, name in enumerate(DOSES):
            generated = embeddings[:,2+v*len(DOSES)+i]
            matching, ranks = retrieval_scores(text, generated, [dict(candidates=list(range(32)), query_count=32)])
            np.testing.assert_allclose(matching.mean(), result['means'][name]['matching'], atol=2e-5)
            result['generation'][name] = dict(FID=fid_low_rank(gt,generated), Matching=float(matching.mean()), R1=float((ranks==1).mean()))
        result['feedback_minus_raw'] = {name:{k:factorial.interval([
            r['metrics']['feedback'][name][k]-r['metrics']['raw'][name][k] for r in records])
            for k in ('relative_accel_rmse','jerk','matching')} for name in DOSES}
        compact(OUT/view/'summary.json', result)


def run(gpu):
    plan = read(OUT/'plan.json')
    assert os.environ['CUDA_VISIBLE_DEVICES'] == factorial.dev.GPU[gpu]
    for key in ('runner', 'evaluator', 'corrector', 'parent', 'publication', 'calibration'):
        verify(plan[key])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pub, base, norm, mean, std, texts, cal = prior.assets()
    job = plan['job']
    verify(job['checkpoint'])
    assert base['calibration'] == plan['calibration']
    tasks = {r['motion_id']:r for r in pub['examples']}
    assert len({tasks[i]['source_group_id'] for i in plan['ids']}) == 32
    references = read(verify(job['references']))
    model, diffusion, encoder, _ = prior.load_model(pub,job,mean,std,'cuda:0')
    evaluator = factorial.evaluation(pub, mean, std)
    ids = plan['ids'][gpu::2]
    start = monotonic()
    for n, mid in enumerate(ids,1):
        record = OUT/'records'/(mid+'.json')
        task = tasks[mid]
        reference = references[mid]
        if not record.exists():
            item = prior.read_item(task)
            history = {r['arm']:r for r in read(verify(plan['receipts'][mid]))}
            assert all((r['mid'],r['noise'],r['checkpoint'])==(mid,reference['noise'],job['checkpoint']) for r in history.values())
            assert history['paired']['source'] == reference['source']
            with np.load(verify(history['off']['source'])) as z:
                off = z['normalized'].copy()
            with np.load(verify(reference['source'])) as z:
                full = z['normalized_humanml263'][0,:,0].T.copy()
            y = prior.conditions(item,norm,task,texts[mid],'paired',encoder,'cuda:0')
            def generate(strength):
                return sample(model,diffusion,y,mid,strength,pub,job,reference['noise'])
            if n == 1:
                # Replay a different endpoint on each GPU to verify zero/one and noise conventions.
                endpoint = full if gpu else off
                np.testing.assert_allclose(generate(float(gpu)),endpoint,rtol=1e-4,atol=2e-4)
            arms = dict(off=off, quarter=generate(.25), half=generate(.5), full=full)
            features = OUT/'features'/(mid+'.npz')
            features.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(features,quarter=arms['quarter'],half=arms['half'])
            fb = factorial.study.timing.bilateral.CommonDifferentialFeedback(item,cal,mean,std,'cuda:0')
            metrics = {}
            with np.load(verify(task['input'])) as z:
                te, gt = prior.co_embeddings(*evaluator[:2],[task],[z['motion']],evaluator[2],prior.Counter())
            embeds = [te[0],gt[0]]
            for view in VIEWS:
                values = arms if view=='raw' else {m:factorial.correct(f,fb) for m,f in arms.items()}
                met,clips,te2,emb = factorial.measure(values,task,item,cal,evaluator,review=True)
                np.testing.assert_allclose(te2,np.broadcast_to(te,te2.shape),atol=2e-5,rtol=0)
                assert all(np.isfinite(x) for m in met.values() for x in m.values() if x is not None)
                metrics[view] = met
                embeds.extend(emb)
                compact(OUT/view/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],gt=item['gt'].round(4).tolist(),metrics=met,motions=clips))
            for name,old in [('off','off'),('full','paired')]:
                for field in ('left_rmse','right_rmse','matching','jerk'):
                    np.testing.assert_allclose(metrics['raw'][name][field],history[old]['metrics'][field],atol=2e-4,rtol=2e-5)
            path = OUT/'embeddings'/(mid+'.npy')
            path.parent.mkdir(parents=True,exist_ok=True)
            np.save(path,np.stack(embeds))
            compact(record,dict(mid=mid,noise=reference['noise'],input=task['input'],features=artifact(features),metrics=metrics))
        else:
            row = read(record)
            assert (row['mid'],row['noise'],row['input'])==(mid,reference['noise'],task['input'])
            verify(row['features'])
        eta = round((monotonic()-start)*(len(ids)-n)/n)
        for view in VIEWS:
            compact(OUT/view/str(gpu)/'progress.json',dict(done=n,total=len(ids),eta_seconds=eta))
        print(prior.now().isoformat(timespec='seconds'),mid,f'{n}/{len(ids)} sources, ETA {eta}s',flush=True)
    with (OUT/'merge.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if all((OUT/'records'/(mid+'.json')).exists() for mid in plan['ids']):
            aggregate(plan)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','0','1'])
    action = parser.parse_args().action
    if action == 'prepare':
        prepare()
    else:
        gpu = int(action)
        with open('/tmp/itm-b0-'+factorial.dev.GPU[gpu]+'.lock','a') as lock, torch.inference_mode():
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(gpu)
