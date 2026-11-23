#!/usr/bin/env python3
"""Fixed-weight deterministic regressors on the same512 sources; no training or resampling."""
import argparse
from collections import defaultdict
import fcntl
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch

from itm.models.mdm_correction import ROOT, artifact, read, verify, array_sha
from itm.models.publication_direct_baselines import make_direct_model
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from run_publication_multimodality import load_architecture
from run_publication_robustness import load_item, augment_retrieval
from run_publication_injection_full_v2 import co_embeddings
from publication_robustness import motion_metrics
from publication_head_full_metrics import fid_low_rank
from publication_head_fid_verification import covariance_support_fid
from publication_multimodality_metrics import bootstrap_means
from evaluate_head_semantics import load_evaluator
from itm_contended_gpu_preflight import preflight_gpu

IDENTITY = 'publication-test-direct-20261023-v1'
PROTOCOL = ROOT/'docs/itm_rework/protocol/publication_test_direct_20261023_v1'
RUN = ROOT/'outputs/itm_rework/method/publication_test_direct_authorized_20261023_v1'
OUT = ROOT/'outputs/itm_rework/analysis'/IDENTITY
DELIVERY = ROOT/'outputs/itm_rework/protocol/publication_test_direct_20261023_v1'
BASE = ROOT/'outputs/itm_rework/analysis/publication-test-main-20261021-v1'
FINAL = ROOT/'outputs/itm_rework/analysis/publication-test-main-final-results-20261023-v1'
OLD = ROOT/'outputs/itm_rework/method/publication_direct_formal_authorized_20261016_v1'
TRAIN = ROOT/'docs/itm_rework/protocol/publication_direct_formal_20261016_v1/plan.json'
ARMS = ['simple_text_imu', 'simple_imu_only']
SEEDS = [20261012, 20261013, 20261014]


def model_inputs(item, text, device):
    """Only observedIMU, mask, timestamps and optional text; noGT motion argument."""
    n = len(item['imu'])
    assert item['imu'].shape == (n, 6, 12)
    assert item['timestamps'].shape == (n,)
    values = [item['imu'][None], np.array([[False, False, False, False, True, False]]),
              np.ones((1, n), bool), item['timestamps'][None], np.asarray(text)[None]]
    return [torch.from_numpy(v).to(device) for v in values]


def prepare():
    assert not any(p.exists() for p in [PROTOCOL, RUN, OUT, DELIVERY])
    scientific_path = ROOT/'docs/itm_rework/protocol/publication_test_main_20261021_v1/plan.json'
    science, train = read(scientific_path), read(TRAIN)
    assert read(BASE/'completion_delivery.json')['status'] == 'passed'
    assert read(FINAL/'completion_delivery.json')['status'] == 'passed'
    models = []
    parity_id = '012696'  # Existing preregistered val preview; no test-result selection.
    for seed in SEEDS:
        for arm in ARMS:
            cp = OLD/str(seed)/'artifacts/checkpoints'/arm/'8000.pt'
            state = torch.load(cp, map_location='cpu', weights_only=True)
            assert state['schema'] == 'publication-direct-v1' and state['updates'] == 8000
            assert state['arm'] == arm and state['seed'] == seed
            assert state['plan'] == artifact(TRAIN) and state['dataset'] == train['dataset']
            parity = OLD/str(seed)/'artifacts/final'/arm/'8000'/(parity_id+'.npz')
            models.append(dict(arm=arm, training_seed=seed, sampling_seed=0,
                id=f'{arm}-{seed}-0', checkpoint=artifact(cp), parity_prediction=artifact(parity)))
    dependencies = science['expected_artifacts'] + [artifact(p) for p in [
        Path(__file__), scientific_path, TRAIN, BASE/'completion_delivery.json', FINAL/'completion_delivery.json',
        FINAL/'results.json', ROOT/'src/itm/models/publication_direct_baselines.py',
        ROOT/'scripts/analyze_publication_test_direct_20261023.py',
        ROOT/'scripts/analyze_publication_test_final_20261023.py',
        ROOT/'scripts/analyze_publication_test_stage3_full_20261022.py',
        ROOT/'scripts/check_publication_test_direct_20261023.cjs',
        ROOT/'src/itm/demo/static/test-direct-review.html', ROOT/'src/itm/demo/static/test-direct-review.js',
        ROOT/'tests/test_publication_test_direct_20261023.py',
        ROOT/'outputs/itm_rework/analysis/publication-direct-formal-20261016-v1/completion_delivery.json']]
    dependencies += [m[k] for m in models for k in ['checkpoint', 'parity_prediction']]
    dependencies += [train['text_cache'], train['dataset']]
    for a in dependencies:
        verify(a)
    for p in [PROTOCOL, OUT, DELIVERY]:
        p.mkdir(parents=True)
    limits = [
        'Same frozen512 sources, train-only normalization and16 fixed32-candidate evaluator groups as completed10752-output main study.',
        'Previously fixed8000-update direct regressors,3 trained seeds. One deterministic prediction per source and model; sampling_seed0 is a sentinel, not a random draw.',
        'No training, checkpoint/CFG/model tuning or source filtering based on test. Original final weights used, no best-of.',
        'Same nativeMDM CLIP encoding in8 sorted64-caption batches, hash checked against all512 main-study sources. IMU-only output must ignore caption.',
        'Head slot4 only: six12D inputs, explicit masks and real timestamps. NoGT motion, root or trajectory enters prediction.',
        'All31 supported control/quality proxies replayed. Full512-source FID/Diversity computed separately for6 deterministic populations, never pooled or duplicated into3 sampling draws.',
        'Reuse all three-draw main outputs in combined table, retain unequal stochastic structures. Source-level effects first average repeats within source; no independent-output bootstrap.',
        'Human semantic annotations pending; formaltest not admitted. Source isolation is not cross-subject or pretraining-unseen certification.',
        'No officialIMUPoser result in this experiment; these two regressors are simple task baselines. Joint/contact/floor proxies do not certify mounted sensors or real devices.']
    plan = dict(version=IDENTITY, scientific_plan=artifact(scientific_path), training_plan=artifact(TRAIN),
        dataset=science['dataset'], models=models, examples=science['examples'],
        parity_id=parity_id, parity_atol=1e-6, text_cache=train['text_cache'],
        preferred_gpu_uuid=science['preferred_gpu_uuid'], expected_artifacts=dependencies,
        training_seeds=SEEDS, sampling_seeds=[0], scientific_limits=limits,
        budget=dict(samples=3072, models=6, training_updates=0, worker_seconds=1800,
                    absolute_seconds=5400, memory_bytes=6*1024**3, minimum_free_bytes=12*1024**3,
                    first_failure_stop=True, automatic_failure_retry=False), formal_test_admitted=False)
    write(PROTOCOL/'plan.json', plan)
    live = read(BASE/'live.json')
    live.update(title='步骤24 · 同512来源的直接回归共同基线', status='prepared', plan=artifact(PROTOCOL/'plan.json'),
        direct_completed_samples=0, direct_total_samples=3072, notes=limits, progress=None,
        stage='确定性基线', summary=read(BASE/'live.json')['summary'])
    live.pop('failure', None)
    write(OUT/'live.json', live)
    print(json.dumps(dict(status='prepared', models=6, samples=3072, training_updates=0)), flush=True)


def worker(context_path):
    plan = read(PROTOCOL/'plan.json')
    ctx = read(context_path)
    assert ctx['plan'] == artifact(PROTOCOL/'plan.json')
    assert os.environ['CUDA_VISIBLE_DEVICES'] == plan['preferred_gpu_uuid']
    for a in plan['expected_artifacts']:
        verify(a)
    started = time.monotonic()
    status = dict(status='running', phase='loading', predictions=0, model_forwards=0,
                  caption_batches=0, semantic_batches=0, training_updates=0)
    def check():
        if time.monotonic()>ctx['deadline']:
            raise TimeoutError('Direct test worker deadline')
        if torch.cuda.is_initialized() and torch.cuda.max_memory_allocated()>plan['budget']['memory_bytes']:
            raise MemoryError('Direct test allocation limit')
    def publish():
        check()
        status.update(elapsed_seconds=time.monotonic()-started,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0)
        write(RUN/'worker_status.json', status)
        live=read(OUT/'live.json');live.update(status='running', progress=status,
                                             direct_completed_samples=status['predictions']);write(OUT/'live.json',live)
    try:
        torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
        torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        science = read(verify(plan['scientific_plan']))
        dataset = read(verify(plan['dataset']))
        mean, std = [np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean', 'motion_std']]
        items = {r['motion_id']:load_item(r) for r in plan['examples']}
        values = load_architecture(science, next(m for m in science['models'] if m['arm']=='absolute'), mean, std)
        text_model = values[0];text = {}
        expected = {}
        for j in science['jobs']:
            if j['stage']==1 and j['arm']=='MDM':
                for r in read(BASE/'rows'/(j['id']+'.json'))['rows']:
                    expected[r['motion_id']] = r['text_embedding_sha256']
        with torch.inference_mode():
            for start in range(0,512,64):
                check();records=sorted(dataset['records'],key=lambda r:r['motion_id'])[start:start+64]
                embedding=text_model.encode_text([r['text'] for r in records]);status['caption_batches']+=1
                for i,r in enumerate(records):
                    value=embedding[:,i:i+1]
                    assert array_sha(value)==expected[r['motion_id']]
                    text[r['motion_id']]=value[0,0].cpu().numpy().copy()
        text_path=RUN/'test_text_cache.npz'
        np.savez_compressed(text_path,ids=np.array(sorted(text)),text=np.array([text[mid] for mid in sorted(text)]))
        del text_model,values;gc.collect();torch.cuda.empty_cache()
        from data_loaders.humanml.scripts.motion_process import recover_from_ric
        normalization=[torch.from_numpy(x).cuda() for x in [mean,std]]
        train=read(verify(plan['training_plan']));olddata=read(verify(train['dataset']))
        oldrecord=next(r for r in olddata['records'] if r['motion_id']==plan['parity_id'])
        with np.load(verify(oldrecord['input'])) as z:
            parity_item={k:z[k].copy() for k in ['imu','timestamps']}
        with np.load(verify(plan['text_cache'])) as z:
            oldids=z['ids'].tolist();oldtext=z['text'][oldids.index(plan['parity_id'])].copy()
        evaluator,vectorizer=load_evaluator(science,torch.device('cpu'))
        means=[mean,std]+[np.load(verify(science['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
        parity=[];passes=[];scalar_replays=0
        for entry in plan['models']:
            check();status.update(phase='prediction',active_model=entry['id']);publish()
            state=torch.load(verify(entry['checkpoint']),map_location='cpu',weights_only=True)
            model=make_direct_model(entry['arm']=='simple_text_imu').cuda().eval()
            model.load_state_dict(state['model_state'],strict=True)
            def forward(item,caption):
                check();status['model_forwards']+=1
                with torch.inference_mode():
                    feature=model(*model_inputs(item,caption,'cuda:0'))[0]
                    motion=recover_from_ric((feature*normalization[1]+normalization[0])[None,None],22).view(-1,22,3)
                assert torch.isfinite(feature).all() and torch.isfinite(motion).all()
                return feature.cpu().numpy(),motion.cpu().numpy()
            f,p=forward(parity_item,oldtext)
            with np.load(verify(entry['parity_prediction'])) as z:
                df=float(np.max(np.abs(f.T[None,:,None]-z['normalized_humanml263'])))
                dp=float(np.max(np.abs(p[None]-z['motion'])))
                np.testing.assert_allclose(f.T[None,:,None],z['normalized_humanml263'],atol=plan['parity_atol'],rtol=0)
                np.testing.assert_allclose(p[None],z['motion'],atol=plan['parity_atol'],rtol=0)
            probe=dict(parity_item,imu=parity_item['imu'].copy());probe['imu'][:,[0,1,2,3,5]]=np.nan
            masked,_=forward(probe,oldtext);np.testing.assert_array_equal(masked,f)
            if entry['arm']=='simple_imu_only':
                altered,_=forward(parity_item,np.full_like(oldtext,np.nan));np.testing.assert_array_equal(altered,f)
            parity.append(dict(model=entry['id'],source=entry['parity_prediction'],feature_max_error=df,
                               motion_max_error=dp,masked_slots_invariant=True,imu_only_ignores_text=entry['arm']=='simple_imu_only'))
            write(DELIVERY/'parity.json',dict(status='passed',rows=parity,formal_test_admitted=False))
            rows=[];features={}
            for ex in plan['examples']:
                mid=ex['motion_id'];f,motion=forward(items[mid],text[mid]);features[mid]=f
                path=RUN/'predictions'/entry['id']/(mid+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,normalized_humanml263=f.T[None,:,None],motion=motion[None],frame_mask=np.ones((1,len(f)),bool))
                metrics=motion_metrics(motion,items[mid],mean,std)
                row=dict(arm=entry['arm'],training_seed=entry['training_seed'],sampling_seed=0,motion_id=mid,
                    source=artifact(path),input=ex['input'],checkpoint=entry['checkpoint'],
                    text_embedding_sha256=expected[mid] if entry['arm']=='simple_text_imu' else None,
                    metrics=metrics,deterministic=True,formal_test_admitted=False)
                rows.append(row);status['predictions']+=1
                compact(OUT/'cases'/entry['id']/(mid+'.json'),dict(motion=motion.tolist(),metrics=metrics,provenance=row))
                if status['predictions']%32==0:publish()
            alltext=np.empty((512,512),np.float32);allmotion=np.empty_like(alltext)
            for group in science['retrieval_groups']:
                indices=group['candidates'];examples=[plan['examples'][i] for i in indices]
                a,b=co_embeddings(evaluator,vectorizer,examples,[features[r['motion_id']] for r in examples],means,type('Guard',(),{'check':lambda _:check(),'state':status})())
                alltext[indices]=a;allmotion[indices]=b
            with np.load(verify(science['semantic_reference'])) as z:
                np.testing.assert_allclose(alltext,z['text'],atol=2e-5,rtol=0);gt=z['gt'].copy()
            augment_retrieval(rows,alltext,allmotion,science['retrieval_groups'])
            for row in rows:
                row.pop('text_embedding');row.pop('motion_embedding')
            embedding=RUN/(entry['id']+'-embeddings.npz')
            np.savez_compressed(embedding,ids=np.array([r['motion_id'] for r in rows]),text=alltext,motion=allmotion)
            for row in rows:
                mid=row['motion_id']
                with np.load(verify(row['source'])) as z:
                    motion=z['motion'][0]
                    np.testing.assert_array_equal(z['normalized_humanml263'][0,:,0].T,features[mid])
                for k,v in motion_metrics(motion,items[mid],mean,std).items():
                    if v is None:assert row['metrics'][k] is None
                    else:np.testing.assert_allclose(row['metrics'][k],v,atol=1e-10,rtol=1e-10);scalar_replays+=1
                compact(OUT/'cases'/entry['id']/(mid+'.json'),dict(motion=motion.tolist(),metrics=row['metrics'],provenance=row))
            independent,support=covariance_support_fid(gt.astype(float),allmotion.astype(float))
            fid=fid_low_rank(gt,allmotion);np.testing.assert_allclose(fid,independent,atol=1e-7,rtol=0)
            rng=np.random.RandomState(20261213);a,b=[rng.choice(512,300,replace=False) for _ in range(2)]
            pop=dict(FID_512=fid,Diversity_300=float(np.linalg.norm(allmotion[a].astype(float)-allmotion[b].astype(float),axis=-1).mean()),sources=512)
            passed=dict(**entry,rows=rows,embeddings=artifact(embedding),population=pop,independent_FID=independent,FID_support=support)
            write(OUT/'passes'/(entry['id']+'.json'),passed);passes.append(artifact(OUT/'passes'/(entry['id']+'.json')))
            live=read(OUT/'live.json');live['population_metrics'][entry['id']]=pop;write(OUT/'live.json',live)
            del model;gc.collect();torch.cuda.empty_cache()
        assert status['predictions']==3072 and status['semantic_batches']==96 and status['caption_batches']==8
        assert scalar_replays==95232
        write(DELIVERY/'numeric_delivery.json',dict(status='passed',predictions=3072,models=6,sources=512,
            motion_quality_scalar_replays=scalar_replays,passes=passes,parity=artifact(DELIVERY/'parity.json'),
            native_CLIP_hashes_equal_sources=512,training_updates=0,stochastic_sampling_repeats_fabricated=False,
            formal_test_admitted=False))
        status.update(status='completed',phase='completed');publish()
    except BaseException as e:
        status.update(status='failed',failure=dict(type=type(e).__name__,message=str(e)))
        write(RUN/'worker_status.json',status);raise


def execute():
    if RUN.exists():raise FileExistsError('No automatic retry')
    plan=read(PROTOCOL/'plan.json')
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    for a in plan['expected_artifacts']:verify(a)
    assert shutil.disk_usage(ROOT).free>=plan['budget']['minimum_free_bytes']
    RUN.mkdir(parents=True)
    started=time.monotonic();completed=[]
    def publish(status,**extra):
        write(RUN/'queue_status.json',dict(status=status,elapsed_seconds=time.monotonic()-started,completed=completed,**extra))
    publish('running')
    try:
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=RUN/'preflight')
            ctx=dict(plan=artifact(PROTOCOL/'plan.json'),deadline=started+plan['budget']['worker_seconds'])
            write(RUN/'execution.json',ctx)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),
                     OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            command=[sys.executable,str(Path(__file__).resolve()),'worker','--context',str(RUN/'execution.json')]
            with (RUN/'worker.log').open('x') as log:
                child=subprocess.Popen(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                write(RUN/'process.json',dict(pid=child.pid,command=command))
                try:code=child.wait(timeout=max(1,ctx['deadline']-time.monotonic()))
                except BaseException:child.kill();child.wait();raise
            assert code==0 and read(RUN/'worker_status.json')['status']=='completed','Direct test worker failed'
            completed.append('numeric_and_parity')
            commands=[
                [sys.executable,str(ROOT/'scripts/analyze_publication_test_direct_20261023.py')],
                ['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_test_direct_20261023.cjs'),str(DELIVERY/'browser'),'--stage','4'],
            ]
            for i,command in enumerate(commands):
                remaining=plan['budget']['absolute_seconds']-(time.monotonic()-started)
                assert remaining>0
                with (RUN/f'delivery-{i}.log').open('x') as log:
                    subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(1200,remaining))
                completed.append(['combined_report','browser'][i]);publish('running')
            assert read(DELIVERY/'browser/browser_check.json')['status']=='passed'
            write(OUT/'completion_delivery.json',dict(status='passed',numeric=artifact(DELIVERY/'numeric_delivery.json'),
                report=artifact(OUT/'report_audit.json'),browser=artifact(DELIVERY/'browser/browser_check.json'),formal_test_admitted=False))
            live=read(OUT/'live.json');live.update(status='completed',progress=None);write(OUT/'live.json',live)
            publish('completed')
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));publish('failed',failure=failure)
        live=read(OUT/'live.json');live.update(status='failed',failure=failure);write(OUT/'live.json',live);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','execute','worker']);parser.add_argument('--context',type=Path)
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='execute':execute()
    else:worker(args.context)
