"""Frozen, source-isolated test replication; four methods share each noise trajectory."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

import run_common_differential_forearms as dev
from itm.models.dual_forearm_feedback import DualForearmFeedback
from itm.models.mdm_correction import ROOT, array_sha
from publication_head_full_metrics import fid_low_rank, retrieval_scores
from run_patent_forearm_overnight import signals

OUT = dev.OUT.parent / 'patent-forearm-test-20261126-v1'
TEST = ROOT/'docs/itm_rework/protocol/publication_test_main_20261021_v1/plan.json'
CACHE = ROOT/'outputs/itm_rework/method/publication_test_direct_authorized_20261023_v1/test_text_cache.npz'
SEED, DRAW = 20261012, 20261112
read, verify, artifact, compact = dev.read, dev.verify, dev.artifact, dev.compact


def prepare():
    test=read(TEST)
    pub,base,norm,_,_,_,_=dev.assets()
    train=read(verify(pub['dataset']))
    testdata=read(verify(test['dataset']))
    assert all(train[k]==testdata[k] for k in ('normalization','motion_mean','motion_std'))
    assert pub['common']['backbone']==test['common']['backbone'] and pub['semantic_assets']==test['semantic_assets']
    examples=test['examples']
    sources={e['source_group_id'] for e in examples}
    assert len(sources)==len(examples)==512 and sources.isdisjoint(r['source_group_id'] for r in train['records'])
    ids=[examples[i]['motion_id'] for g in test['retrieval_groups'] for i in g['candidates']]
    assert len(set(ids))==len(ids)==512
    prior=read(dev.OUT/'0'/'plan.json')
    job,=[j for j in prior['grid'] if j['training_seed']==SEED and j['sampling_seed']==DRAW]
    verify(prior['feedback'])
    verify(read(verify(prior['original']))['feedback'])
    verify(job['checkpoint'])
    refs={}
    historical=[]
    for j in test['jobs']:
        if j['arm']=='MDM' and j['sampling_seed']==DRAW:
            path=dev.OUT.parent/'publication-test-main-20261021-v1/rows'/(j['id']+'.json')
            historical.append(artifact(path))
            for r in read(path)['rows']:
                refs[r['motion_id']]={k:r[k] for k in ('random_plan_id','text_embedding_sha256','input')}
    assert set(refs)==set(ids)
    with np.load(CACHE) as z:
        texts=dict(zip(z['ids'].tolist(),z['text']))
    assert set(texts)==set(ids)
    for e in examples:
        mid=e['motion_id']
        assert refs[mid]['input']==e['input'] and array_sha(texts[mid])==refs[mid]['text_embedding_sha256']
        item=dev.read_item(e)
        assert len(item['timestamps'])==e['frames'] and np.isfinite(item['gt']).all()
        np.testing.assert_allclose(np.diff(item['timestamps']),.05,atol=2e-6,rtol=0)
        np.testing.assert_array_equal(signals(item,norm,False),item['imu'])
    plan=dict(test=artifact(TEST),calibration=base['calibration'],cache=artifact(CACHE),job=job,
              validation_plan=artifact(dev.OUT/'0'/'plan.json'),validation_result=artifact(dev.OUT/'summary.json'),
              runner=artifact(Path(__file__)),ids=ids,references=refs,noise_receipts=historical,
              arms=dev.ARMS,formal_test_admitted=test['formal_test_admitted'],source_count=len(sources),
              test_use_policy=test['test_use_policy'],planned_samples=2048)
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=dict(plan,arms=list(dev.ARMS)):
        raise ValueError('Frozen test identity mismatch')
    compact(OUT/'plan.json',plan)


def generate(arm,model,diff,kwargs,item,cal,mean,std):
    feedback=None
    if arm in ('shared','local'):
        feedback=DualForearmFeedback(arm,item,cal,mean,std,'cuda:0')
    if arm=='combined':
        feedback=dev.combined.CommonDifferentialFeedback(item,cal,mean,std,'cuda:0')
    prediction,noise=dev.sample_feedback_ddpm(model,diff,feedback=feedback,**kwargs)
    trace=[] if feedback is None else feedback.trace
    if feedback is not None and len(trace)!=len(dev.first.FEEDBACK_STEPS):
        raise ValueError('Unexpected feedback schedule')
    return prediction,noise[0]['random_plan_id'],trace


def aggregate(ids,plan):
    rows={}
    for i,mid in enumerate(ids):
        r=read(OUT/str(i%2)/'records'/(mid+'.json'))
        assert r['mid']==mid and r['noise']==plan['references'][mid]['random_plan_id']
        rows[mid]=r['metrics']
    return dev.summarize([rows],ids)


def population(test,ids,evaluator,vec,means):
    examples=test['examples']
    n=len(examples)
    idx={mid:i%2 for i,mid in enumerate(ids)}
    result={}
    with np.load(verify(test['semantic_reference'])) as ref:
        np.testing.assert_array_equal(ref['ids'],[e['motion_id'] for e in examples])
        text,gt=ref['text'],ref['gt']
    rng=np.random.RandomState(20261213)
    a,b=[rng.choice(n,300,replace=False) for _ in range(2)]
    for arm in dev.ARMS:
        emb=np.empty_like(gt)
        for group in test['retrieval_groups']:
            indices=group['candidates']
            tasks=[examples[i] for i in indices]
            features=[]
            for e in tasks:
                mid=e['motion_id']
                receipt=read(OUT/str(idx[mid])/'records'/(mid+'.json'))
                with np.load(verify(receipt['source'])) as z:
                    features.append(z[arm])
            te,me=dev.co_embeddings(evaluator,vec,tasks,features,means,dev.Counter())
            np.testing.assert_allclose(te,text[indices],rtol=0,atol=2e-5)
            emb[indices]=me
        matching,ranks=retrieval_scores(text,emb,test['retrieval_groups'])
        result[arm]=dict(FID=fid_low_rank(gt,emb),Diversity_300=float(np.linalg.norm(emb[a]-emb[b],axis=-1).mean()),
                         Matching=float(matching.mean()),**{f'R@{k}':float((ranks<=k).mean()) for k in (1,2,3)})
    return result


def publish(plan,test,evaluator,vec,means):
    ids=plan['ids']
    with open(OUT/'aggregate.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for n in (32,512):
            path=OUT/('first32.json' if n==32 else 'summary.json')
            if path.exists() or not all((OUT/str(i)/'records'/(ids[n-2+i]+'.json')).exists() for i in (0,1)):
                continue
            result=aggregate(ids[:n],plan)
            if n==512:
                result['generation']=population(test,ids,evaluator,vec,means)
            compact(path,result)


def run(gpu,out):
    plan=read(OUT/'plan.json')
    for key in ('test','cache','runner','validation_plan','validation_result','calibration'):
        verify(plan[key])
    frozen=read(verify(plan['validation_plan']))
    verify(frozen['feedback'])
    verify(read(verify(frozen['original']))['feedback'])
    test=read(TEST)
    pub,_,norm,mean,std,_,cal=dev.assets()
    job=plan['job']
    tasks={e['motion_id']:e for e in test['examples']}
    ids=plan['ids'][gpu::2]
    with np.load(CACHE) as z:
        texts=dict(zip(z['ids'].tolist(),z['text']))
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.set_float32_matmul_precision('highest')
    model,diff,encoder,backbone=dev.load_model(pub,job,mean,std,'cuda:0')
    evaluator,vec=dev.load_evaluator(test,torch.device('cpu'))
    means=[mean,std]+[np.load(verify(test['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
    times=[]
    group={}
    for idx,mid in enumerate(ids,1):
        receipt=out/'records'/(mid+'.json')
        ref=plan['references'][mid]
        if receipt.exists():
            row=read(receipt)
            assert row['mid']==mid and row['noise']==ref['random_plan_id'] and row['checkpoint']==job['checkpoint']
            verify(row['source'])
        else:
            if shutil.disk_usage(out).free<1024**3:
                raise OSError('Less than 1 GiB free')
            start=time.monotonic()
            task=tasks[mid]
            item=dev.read_item(task)
            y=dev.conditions(item,norm,task,texts[mid],'paired',encoder,'cuda:0')
            kwargs=dict(y=y,lengths=y['lengths'],case_ids=['publication-head-test-'+mid],sample_seed=DRAW,
                        backbone_id=test['common']['backbone']['sha256'])
            clips,metrics,traces,features={},{},{},{}
            for arm in dev.ARMS:
                pred,noise,trace=generate(arm,model,diff,kwargs,item,cal,mean,std)
                assert noise==ref['random_plan_id']
                f=pred[0,:,0].T.cpu().numpy()
                motion=backbone.decode_motion(pred)[0].detach().cpu().numpy()
                np.testing.assert_allclose(dev.recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy(),motion,atol=2e-5,rtol=0)
                met,curves=dev.measurement(motion,item,cal)
                te,me=dev.co_embeddings(evaluator,vec,[task],[f],means,dev.Counter())
                met['matching']=float(np.linalg.norm(te-me))
                met['relative_accel_rmse']=dev.first.side_difference(motion,item,cal)
                metrics[arm]=dict({k:met[k] for k in dev.first.FIELDS},**dev.repeat.geometry(motion))
                clips[arm]=dict(metrics=metrics[arm],curves=curves,motion=motion.round(4).tolist())
                traces[arm]=trace
                features[arm]=f
            fp=out/'features'/(mid+'.npz')
            fp.parent.mkdir(exist_ok=True,parents=True)
            np.savez_compressed(fp,**features)
            row=dict(mid=mid,noise=ref['random_plan_id'],checkpoint=job['checkpoint'],input=task['input'],
                     source=artifact(fp),metrics=metrics,traces=traces)
            compact(out/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],gt=item['gt'].round(4).tolist(),clips=clips))
            compact(receipt,row)
            times.append(time.monotonic()-start)
        group[mid]=row['metrics']
        compact(out/'review_index.json',dict(ids=ids[:idx]))
        if idx==16 or idx==256:
            publish(plan,test,evaluator,vec,means)
        eta=round(np.mean(times[-24:])*(256-idx)) if times else None
        progress=dict(status='running',job='双前臂 test · 权重 20261012 · 采样 20261112',finished=idx*4,total=1024,
                      generated=idx*4,planned_new=1024,eta_seconds=eta,updated=dev.now().isoformat(timespec='seconds'))
        compact(out/'progress.json',progress)
        print(progress['updated'],mid,f'{4*idx}/1024, ETA {eta}s',flush=True)
    compact(out/'summary.json',dev.summarize([group],ids))
    compact(out/'progress.json',dict(progress,status='completed',eta_seconds=0,updated=dev.now().isoformat(timespec='seconds')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('prepare','0','1'))
    action=parser.parse_args().action
    if action=='prepare':
        prepare()
    else:
        i=int(action);out=OUT/action
        out.mkdir(exist_ok=True,parents=True)
        assert os.environ['CUDA_VISIBLE_DEVICES']==dev.GPU[i]
        torch.set_num_threads(2)
        with open('/tmp/itm-b0-'+dev.GPU[i]+'.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (out/'progress.json').exists() and read(out/'progress.json')['status']=='completed':
                raise SystemExit(0)
            if dev.GPU[i] in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines():
                raise RuntimeError('Requested GPU in use')
            compact(out/'progress.json',dict(status='loading',finished=0,total=1024,generated=0,planned_new=1024,updated=dev.now().isoformat(timespec='seconds')))
            try:
                run(i,out)
            except Exception as exc:
                compact(out/'progress.json',dict(read(out/'progress.json'),status='failed',error=repr(exc)))
                raise
