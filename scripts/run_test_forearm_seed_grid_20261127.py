"""Complete the frozen 3 x 3 forearm test grid using the first cell as an archive."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

import run_test_forearm_feedback_20261126 as pilot
from run_test_forearm_feedback_20261126 import artifact, compact, dev, read, verify

OUT = pilot.OUT.parent/'patent-forearm-test-grid-20261127-v1'
# The first concurrent pair isolates a change of sampling noise and a change of weights.
PAIRS = ((12,13),(13,12),(12,14),(14,12),(13,13),(14,13),(13,14),(14,14))


def stages(plan, gpu):
    return plan['jobs'][gpu::2]


def prepare():
    original = read(pilot.OUT/'plan.json')
    for k in ('runner','test','calibration','validation_plan','cache'):
        verify(original[k])
    validated = read(verify(original['validation_plan']))
    verify(validated['feedback'])
    verify(read(verify(validated['original']))['feedback'])
    jobs = {(j['training_seed'],j['sampling_seed']):j for j in validated['grid']}
    ids = original['ids']
    archive = {}
    for i,mid in enumerate(ids):
        r = read(pilot.OUT/str(i%2)/'records'/(mid+'.json'))
        assert (r['mid'],r['input'],r['checkpoint'],r['noise']) == (mid,original['references'][mid]['input'],
                original['job']['checkpoint'],original['references'][mid]['random_plan_id'])
        verify(r['source'])
        archive[mid] = r['metrics']
    old = read(pilot.OUT/'summary.json')
    check = dev.summarize([archive],ids)
    assert all(check[k]==old[k] for k in check)
    test = read(verify(original['test']))
    noises, receipts = {}, []
    for j in test['jobs']:
        if j['arm']!='MDM':
            continue
        path = dev.OUT.parent/'publication-test-main-20261021-v1/rows'/(j['id']+'.json')
        receipts.append(artifact(path))
        noise = noises.setdefault(str(j['sampling_seed']),{})
        for r in read(path)['rows']:
            mid = r['motion_id']
            assert r['input']==original['references'][mid]['input']
            assert r['text_embedding_sha256']==original['references'][mid]['text_embedding_sha256'] and mid not in noise
            noise[mid] = r['random_plan_id']
    assert len(noises)==3 and all(set(n)==set(ids) for n in noises.values())
    queue = [jobs[20261000+w,20261100+d] for w,d in PAIRS]
    assert len({j['id'] for j in [original['job'],*queue]})==len(jobs)==9
    for j in queue:
        verify(j['checkpoint'])
    plan = dict(jobs=queue, ids=ids, pilot_plan=artifact(pilot.OUT/'plan.json'), pilot_summary=artifact(pilot.OUT/'summary.json'),
                noise=noises, noise_receipts=receipts, runner=artifact(Path(__file__)), planned_new=len(queue)*len(ids)*4,
                review_ids=ids[:32], formal_test_admitted=original['formal_test_admitted'])
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=plan:
        raise ValueError('Queue identity changed')
    compact(OUT/'archive.json',archive)
    compact(OUT/'plan.json',plan)


def evaluate_population(test, directory, evaluator, vec, means):
    tasks = test['examples']
    with np.load(verify(test['semantic_reference'])) as ref:
        np.testing.assert_array_equal(ref['ids'],[t['motion_id'] for t in tasks])
        text, gt = ref['text'],ref['gt']
    embeddings = {a:np.empty_like(gt) for a in dev.ARMS}
    for group in test['retrieval_groups']:
        indices = group['candidates']
        examples = [tasks[i] for i in indices]
        features = {a:[] for a in dev.ARMS}
        for task in examples:
            row = read(directory/'records'/(task['motion_id']+'.json'))
            with np.load(verify(row['source'])) as z:
                for arm in dev.ARMS:
                    features[arm].append(z[arm])
        for arm in dev.ARMS:
            te,me = dev.co_embeddings(evaluator,vec,examples,features[arm],means,dev.Counter())
            np.testing.assert_allclose(te,text[indices],rtol=0,atol=2e-5)
            embeddings[arm][indices] = me
    rng = np.random.RandomState(20261213)
    a,b = [rng.choice(512,300,replace=False) for _ in range(2)]
    result = {}
    for arm,emb in embeddings.items():
        matching,ranks = pilot.retrieval_scores(text,emb,test['retrieval_groups'])
        result[arm] = dict(FID=pilot.fid_low_rank(gt,emb),Diversity_300=float(np.linalg.norm(emb[a]-emb[b],axis=-1).mean()),
                           Matching=float(matching.mean()),**{f'R@{k}':float((ranks<=k).mean()) for k in (1,2,3)})
    return result


def sample_source(directory, task, item, text, model_bundle, evaluation, job, noise, review):
    mid = task['motion_id']
    model,diff,encoder,backbone = model_bundle
    evaluator,vec,means,norm,cal,backbone_id = evaluation
    mean,std = means[:2]
    y = dev.conditions(item,norm,task,text,'paired',encoder,'cuda:0')
    kwargs = dict(y=y,lengths=y['lengths'],case_ids=['publication-head-test-'+mid],
                  sample_seed=job['sampling_seed'],backbone_id=backbone_id)
    features, metrics, traces, clips = {}, {}, {}, {}
    for arm in dev.ARMS:
        pred,rng,trace = pilot.generate(arm,model,diff,kwargs,item,cal,mean,std)
        if rng!=noise:
            raise ValueError('Noise receipt mismatch')
        f = pred[0,:,0].T.cpu().numpy()
        motion = backbone.decode_motion(pred)[0].detach().cpu().numpy()
        np.testing.assert_allclose(dev.recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy(),motion,atol=2e-5,rtol=0)
        met,curves = dev.measurement(motion,item,cal)
        te,me = dev.co_embeddings(evaluator,vec,[task],[f],means,dev.Counter())
        met['matching'] = float(np.linalg.norm(te-me))
        met['relative_accel_rmse'] = dev.first.side_difference(motion,item,cal)
        metrics[arm] = dict({k:met[k] for k in dev.first.FIELDS},**dev.repeat.geometry(motion))
        traces[arm],features[arm] = trace,f
        if review:
            clips[arm] = dict(metrics=metrics[arm],curves=curves,motion=motion.round(4).tolist())
    fp = directory/'features'/(mid+'.npz')
    fp.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(fp,**features)
    if review:
        compact(directory/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],gt=item['gt'].round(4).tolist(),clips=clips))
    row = dict(mid=mid,noise=noise,checkpoint=job['checkpoint'],input=task['input'],metrics=metrics,traces=traces,source=artifact(fp))
    compact(directory/'records'/(mid+'.json'),row)
    return row


def merge(plan):
    with open(OUT/'merge.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        dirs = [OUT/str(i%2)/j['id'] for i,j in enumerate(plan['jobs'])]
        if not all((p/'summary.json').exists() for p in dirs):
            return
        groups = [read(OUT/'archive.json'),*[read(p/'metrics.json') for p in dirs]]
        assert all(set(group)==set(plan['ids']) for group in groups)
        result = dev.summarize(groups,plan['ids'])
        summaries = [read(verify(plan['pilot_summary'])),*[read(p/'summary.json') for p in dirs]]
        result['generation'] = {a:{k:float(np.mean([s['generation'][a][k] for s in summaries]))
                                    for k in summaries[0]['generation'][a]} for a in dev.ARMS}
        result['generation_aggregation'] = 'equal mean of nine 512-source evaluations'
        result['cells'] = [read(verify(plan['pilot_plan']))['job']['id'],*[j['id'] for j in plan['jobs']]]
        compact(OUT/'summary.json',result)


def run(gpu):
    out = OUT/str(gpu)
    plan = read(OUT/'plan.json')
    verify(plan['runner'])
    original = read(verify(plan['pilot_plan']))
    verify(original['runner'])
    frozen = read(verify(original['validation_plan']))
    verify(frozen['feedback'])
    verify(read(verify(frozen['original']))['feedback'])
    verify(original['calibration'])
    test = read(verify(original['test']))
    tasks = {r['motion_id']:r for r in test['examples']}
    with np.load(verify(original['cache'])) as z:
        texts = dict(zip(z['ids'].tolist(),z['text']))
    pub,_,norm,mean,std,_,cal = dev.assets()
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision('highest')
    evaluator,vec = dev.load_evaluator(test,torch.device('cpu'))
    means = [mean,std]+[np.load(verify(test['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
    evaluation = (evaluator,vec,means,norm,cal,test['common']['backbone']['sha256'])
    times = []
    ids = plan['ids']
    queue = stages(plan,gpu)
    for pos,job in enumerate(queue):
        directory = out/job['id']
        if (directory/'summary.json').exists():
            continue
        model_bundle = dev.load_model(pub,job,mean,std,'cuda:0')
        group = {}
        for idx,mid in enumerate(ids,1):
            path = directory/'records'/(mid+'.json')
            ref = plan['noise'][str(job['sampling_seed'])][mid]
            if path.exists():
                row = read(path)
                assert (row['mid'],row['noise'],row['checkpoint'],row['input'])==(mid,ref,job['checkpoint'],tasks[mid]['input'])
                verify(row['source'])
            else:
                if shutil.disk_usage(out).free<1024**3:
                    raise OSError('Less than 1 GiB free')
                start = time.monotonic()
                row = sample_source(directory,tasks[mid],dev.read_item(tasks[mid]),texts[mid],model_bundle,evaluation,job,ref,idx<=32)
                times.append(time.monotonic()-start)
            group[mid] = row['metrics']
            if idx<=32:
                compact(directory/'review_index.json',dict(ids=ids[:idx]))
            if idx==32:
                compact(directory/'first32.json',dev.summarize([group],ids[:32]))
            done = pos*len(ids)+idx
            speed = np.mean(times[-24:]) if times else None
            progress = dict(status='running',job=job['id'],finished=4*done,total=8192,generated=4*done,planned_new=8192,
                eta_seconds=round(speed*(2048-done)) if speed else None,cell_eta_seconds=round(speed*(512-idx)) if speed else None,
                cell_sources=idx,cell_index=pos,updated=dev.now().isoformat(timespec='seconds'))
            compact(out/'progress.json',progress)
            print(progress['updated'],job['id'],mid,f'{4*done}/8192, cell ETA {progress["cell_eta_seconds"]}s, queue ETA {progress["eta_seconds"]}s',flush=True)
        report = dev.summarize([group],ids)
        report['generation'] = evaluate_population(test,directory,evaluator,vec,means)
        compact(directory/'metrics.json',group)
        compact(directory/'summary.json',report)
        del model_bundle
        torch.cuda.empty_cache()
    merge(plan)
    compact(out/'progress.json',dict(read(out/'progress.json'),status='completed',generated=8192,finished=8192,
                                     eta_seconds=0,cell_eta_seconds=0,updated=dev.now().isoformat(timespec='seconds')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('prepare','0','1'))
    action=parser.parse_args().action
    if action=='prepare':
        prepare()
    else:
        gpu=int(action)
        out=OUT/action
        out.mkdir(exist_ok=True,parents=True)
        assert os.environ['CUDA_VISIBLE_DEVICES']==dev.GPU[gpu]
        torch.set_num_threads(2)
        with open('/tmp/itm-b0-'+dev.GPU[gpu]+'.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (out/'progress.json').exists() and read(out/'progress.json')['status']=='completed':
                raise SystemExit(0)
            if dev.GPU[gpu] in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines():
                raise RuntimeError('Requested GPU in use')
            compact(out/'progress.json',dict(status='loading',finished=0,total=8192,generated=0,planned_new=8192,updated=dev.now().isoformat(timespec='seconds')))
            try:
                run(gpu)
            except Exception as exc:
                compact(out/'progress.json',dict(read(out/'progress.json'),status='failed',error=repr(exc)))
                raise
