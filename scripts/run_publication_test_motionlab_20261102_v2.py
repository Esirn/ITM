#!/usr/bin/env python3
"""Three bounded frozen-weight MotionLab test stages, with CPU/browser delivery gates."""
import argparse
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
from itm.models.mdm_correction import ROOT,artifact,read,verify,array_sha
from itm.models.publication_motionlab import make_adapter,convert_features,sample,addressed_seed
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from run_publication_robustness import load_item
from publication_robustness import motion_metrics
from baseline_test_common_20261102 import unique_artifacts
from itm_contended_gpu_preflight import preflight_gpu

PROTOCOL=ROOT/'docs/itm_rework/protocol/publication_test_motionlab_20261102_v2'
RUN=ROOT/'outputs/itm_rework/method/publication_test_motionlab_authorized_20261102_v2'
OUT=ROOT/'outputs/itm_rework/analysis/publication-test-motionlab-20261102-v2'
DELIVERY=ROOT/'outputs/itm_rework/protocol/publication_test_motionlab_20261102_v2'
TRAIN=ROOT/'docs/itm_rework/protocol/publication_motionlab_formal_20261017_v3/plan.json'
OLD=ROOT/'outputs/itm_rework/method/publication_motionlab_formal_authorized_20261017_v3'
SCIENCE=ROOT/'docs/itm_rework/protocol/publication_test_main_20261021_v1/plan.json'
SEEDS=[20261012,20261013,20261014];SAMPLES=[20261112,20261113,20261114]


def job_matrix(models,groups):
    return [dict(model,stage=stage,sampling_seed=sample_seed,group=gi,indices=g['candidates'],
                 population=f"{model['arm']}-{model['training_seed'] or 0}-{sample_seed}",
                 id=f"{model['arm']}-{model['training_seed'] or 0}-{sample_seed}--group{gi:02}")
            for stage,sample_seed in enumerate(SAMPLES,1) for gi,g in enumerate(groups) for model in models]


def prepare():
    assert not any(p.exists() for p in [PROTOCOL,RUN,OUT,DELIVERY])
    old,science=read(TRAIN),read(SCIENCE)
    assert read(ROOT/'outputs/itm_rework/analysis/publication-motionlab-formal-20261017-v3/completion_delivery.json')['status']=='passed'
    models=[dict(arm='motionlab_text',training_seed=None,checkpoint=old['checkpoint'])]
    for seed in SEEDS:
        cp=artifact(OLD/str(seed)/'artifacts/checkpoints/8000.pt');state=torch.load(verify(cp),map_location='cpu',weights_only=True)
        assert state['updates']==8000 and state['seed']==seed and state['base']==old['checkpoint'] and state['plan']==artifact(TRAIN)
        models.append(dict(arm='motionlab_imu',training_seed=seed,checkpoint=cp))
    parity=[];olddata=read(verify(old['dataset']));oldrecords={r['motion_id']:r for r in olddata['records']}
    for model in models:
        seed=model['training_seed'] or SEEDS[0]
        for mid in ['001539','002137','014437','012696']:
            parity.append(dict(model=model,motion_id=mid,input=oldrecords[mid]['input'],
                source=artifact(OLD/str(seed)/'artifacts/final/8000'/f"{model['arm']}-20261112"/(mid+'.npz'))))
    deps=old['expected_artifacts']+[artifact(p) for p in [Path(__file__),TRAIN,SCIENCE,
        ROOT/'scripts/analyze_publication_test_motionlab_20261102_v2.py',ROOT/'scripts/baseline_test_common_20261102.py',
        ROOT/'scripts/check_publication_test_motionlab_20261102_v2.cjs',ROOT/'src/itm/demo/static/test-baselines-20261102.js',
        ROOT/'src/itm/demo/static/test-motionlab-20261102-v2.html',ROOT/'tests/test_motionlab_test_matrix_20261102.py',ROOT/'scripts/publication_motionlab_cache_20261102_v2.py',ROOT/'outputs/itm_rework/protocol/motionlab_cache_diagnostic_20261102_v1/status.json',
        ROOT/'outputs/itm_rework/analysis/publication-motionlab-formal-20261017-v3/completion_delivery.json']]
    deps += [m['checkpoint'] for m in models]+[p[k] for p in parity for k in ['input','source']]
    deps=unique_artifacts(deps)
    for a in deps:verify(a)
    jobs=job_matrix(models,science['retrieval_groups']);assert len(jobs)==192
    plan=dict(version='publication-test-motionlab-20261102-v2',scientific_plan=artifact(SCIENCE),training_plan=artifact(TRAIN),
        dataset=science['dataset'],examples=science['examples'],models=models,jobs=jobs,parity=parity,
        retrieval_groups=science['retrieval_groups'],sampling_seeds=SAMPLES,training_seeds=SEEDS,
        preferred_gpu_uuid=science['preferred_gpu_uuid'],rfmotion_python=old['rfmotion_python'],expected_artifacts=deps,
        sampling=old['sampling'],parity_feature_atol=1e-4,parity_motion_atol_m=1e-4,
        cache_policy=dict(max_frames=196,initialization='Prime all registered XPos caches to fixed196 frames before any denoiser call; reproduces historical first validation maximum',test_tuned=False),
        predecessor_failure=artifact(ROOT/'outputs/itm_rework/method/publication_test_motionlab_authorized_20261102_v1/queue_status.json'),
        budget=dict(samples=6144,stage_samples=2048,stages=3,training_updates=0,stage_seconds=14400,
            absolute_seconds=50400,memory_bytes=12*1024**3,base_free_bytes=8*1024**3,
            per_output_bound_bytes=1024**2,delivery_reserve_bytes=2*1024**3,
            first_failure_stop=True,automatic_failure_retry=False),formal_test_admitted=False)
    notes=[
        'Fixed196-frame XPos cache reproduces historical validation warmup; controls execution-order dependence without changing weights, captions, CFG or steps.',
        'Same512 frozen sources, source/physical-file isolated from1280train/157val. No source, caption, model or sampling-parameter selection using test.',
        'Frozen MotionLab release snapshot98cc88, original checkpoint and externalCLIP identities; existing final8000-update IMU weights, no retraining.',
        'Text-only three draws; IMU three trained seeds times three draws. Three bounded stages each2048 outputs; no duplicated text-only training seeds.',
        'Native77-token CLIP,201 schedule points/200 actual Euler calls, textCFG5.75 and IMU/joint1.0. Same addressed noise withinMotionLab, not claimed identical toMDM.',
        'IMU inference only receives headslot4 normalized world acceleration/orientation, masks and true timestamps. NoGT motion, root path or sensor positions supplied.',
        'Official native motion normalization inherited; IMU normalization from1280train only, test never fitted. Common fullbody evaluator and fixed16 retrieval groups.',
        'Matching/R@1/2/3 on fixed32-candidate groups; FID/Diversity only complete512-source populations. No partial32 FID or pooled repeated outputs.',
        'Joint, jerk and contact/floor proxies retained. Human semantics pending; source isolation does not certify subject/pretraining-unseen or real-device performance.']
    for p in [PROTOCOL,OUT,DELIVERY]:p.mkdir(parents=True)
    write(PROTOCOL/'plan.json',plan)
    group0=science['retrieval_groups'][0]['candidates'];first=[science['examples'][i]['motion_id'] for i in group0]
    write(OUT/'live.json',dict(title='512来源 · MotionLab文本／文本＋IMU冻结权重对照',status='prepared',plan=artifact(PROTOCOL/'plan.json'),
        examples=science['examples'],initial_source=first[0],first_group_ids=first,training_seeds=SEEDS,sampling_seeds=SAMPLES,
        stage=1,completed_samples=0,total_samples=6144,summary=[],population_metrics={},effects={},progress=None,notes=notes,
        summary_scope='等待首个固定32来源共同组；之后汇总只使用已数值核验的完整组／阶段。中途数值不是最终3×3，人工语义仍待审。'))
    print(json.dumps(dict(status='prepared',jobs=192,outputs=6144,frozen_dependencies=len(deps))),flush=True)


def worker(stage):
    from publication_motionlab_runtime_v2 import load_backbone,parameter_digest
    from publication_motionlab_text_cache import load_text_cache
    plan=read(PROTOCOL/'plan.json');ctx=read(RUN/f'stage{stage}/execution.json');old=read(verify(plan['training_plan']))
    assert ctx['plan']==artifact(PROTOCOL/'plan.json') and os.environ['CUDA_VISIBLE_DEVICES']==plan['preferred_gpu_uuid']
    for a in plan['expected_artifacts']:verify(a)
    started=time.monotonic();state=dict(status='running',phase='loading',stage=stage,samples=0,caption_batches=0,
        sampling_denoiser_calls=0,parity_denoiser_calls=0,training_updates=0)
    def check():
        if time.monotonic()>ctx['deadline']:raise TimeoutError('MotionLab stage deadline')
        if torch.cuda.is_initialized() and torch.cuda.max_memory_allocated()>plan['budget']['memory_bytes']:raise MemoryError('MotionLab allocation cap')
    def publish():
        check();state.update(elapsed_seconds=time.monotonic()-started,peak_allocated_bytes=torch.cuda.max_memory_allocated())
        write(RUN/f'stage{stage}/worker_status.json',state)
        live=read(OUT/'live.json');live.update(status='running',stage=stage,progress=state,completed_samples=(stage-1)*2048+state['samples']);write(OUT/'live.json',live)
    try:
        torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats();torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        model,dm=load_backbone(old);base_digest=parameter_digest(model);check()
        from publication_motionlab_cache_20261102_v2 import initialize_native_cache
        cache_state=initialize_native_cache(model,plan['cache_policy']['max_frames'])
        write(RUN/f'stage{stage}/native_cache_initialization.json',cache_state)
        assert all(r['frames']<=196 for r in plan['examples'])
        dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
        native_mean,native_std=dm.mean.numpy(),dm.std.numpy()
        data={r['motion_id']:load_item(r) for r in plan['examples']};roundtrip=0.
        if stage==1:
            with torch.no_grad():
                for item in data.values():
                    native=convert_features(item['motion'],mean,std,native_mean,native_std)
                    roundtrip=max(roundtrip,float(np.abs(dm.feats2joints(torch.from_numpy(native)).numpy()-item['gt']).max()))
            assert roundtrip<2e-5
            ids=sorted(data);pooled=[];hidden=[];scope=[]
            with torch.no_grad():
                for start in range(0,512,64):
                    check();mids=ids[start:start+64];captions=[data[mid]['text'] for mid in mids]
                    values=model.text_encoder(captions);pooled.append(values[0].cpu().numpy());hidden.append(values[1].cpu().numpy())
                    raw=model.text_encoder.tokenizer(captions,truncation=False).input_ids
                    scope += [dict(motion_id=mid,native_tokens=len(tokens),truncated=len(tokens)>77) for mid,tokens in zip(mids,raw)]
                    state['caption_batches']+=1
                empty_tuple=model.text_encoder([''])
            path=RUN/'native_test_text_cache.npz'
            np.savez_compressed(path,ids=np.array(ids),pooled=np.concatenate(pooled),hidden=np.concatenate(hidden),
                empty_pooled=empty_tuple[0].cpu().numpy(),empty_hidden=empty_tuple[1].cpu().numpy())
            write(OUT/'native_text_scope.json',scope);write(RUN/'native_cache_receipt.json',dict(cache=artifact(path),scope=artifact(OUT/'native_text_scope.json'),sources=512))
        receipt=read(RUN/'native_cache_receipt.json');cache,empty_arrays=load_text_cache(verify(receipt['cache']),sorted(data))
        empty=tuple(torch.from_numpy(v).cuda() for v in empty_arrays)
        adapters={}
        for entry in plan['models'][1:]:
            adapter=make_adapter().cuda().eval();payload=torch.load(verify(entry['checkpoint']),map_location='cpu',weights_only=True)
            adapter.load_state_dict(payload['adapter'],strict=True)
            for p in adapter.parameters():p.requires_grad_(False)
            assert not torch.count_nonzero(adapter.output.bias)
            adapters[entry['training_seed']]=adapter
        def text(mid,table=cache):return tuple(torch.from_numpy(v).cuda() for v in table[mid])
        def tokens(item,seed):
            n=len(item['imu'])
            values=adapters[seed](torch.from_numpy(item['imu'][None]).cuda(),torch.tensor([[False]*4+[True,False]],device='cuda:0'),
                torch.ones((1,n),dtype=torch.bool,device='cuda:0'),torch.from_numpy(item['timestamps'][None]).cuda(),torch.tensor([True],device='cuda:0'))
            assert values[1].item();return values[0]
        if stage==1:
            state['phase']='historical_parity';publish();olddata=read(verify(old['dataset']))
            oldcache,oldempty=load_text_cache(verify(old['text_cache']),sorted(r['motion_id'] for r in olddata['records']))
            oldrecords={r['motion_id']:r for r in olddata['records']};checks=[]
            for entry in plan['parity']:
                check();m=entry['model'];mid=entry['motion_id']
                with np.load(verify(entry['input'])) as z:item={k:z[k].copy() for k in ['imu','timestamps']}
                seed=addressed_seed(old['checkpoint']['sha256'],20261112,mid)
                with torch.no_grad():
                    native,calls=sample(model,text(mid,oldcache),tuple(torch.from_numpy(v).cuda() for v in oldempty),len(item['imu']),seed,
                        tokens(item,m['training_seed']) if m['arm']=='motionlab_imu' else None,present=m['arm']=='motionlab_imu')
                    joints=dm.feats2joints(native)
                assert calls==200;state['parity_denoiser_calls']+=calls
                with np.load(verify(entry['source'])) as z:
                    df=float(np.abs(native[0].cpu().numpy()-z['native_motionlab263']).max());dj=float(np.abs(joints.cpu().numpy()-z['motion']).max())
                    np.testing.assert_allclose(native[0].cpu().numpy(),z['native_motionlab263'],atol=plan['parity_feature_atol'],rtol=0)
                    np.testing.assert_allclose(joints.cpu().numpy(),z['motion'],atol=plan['parity_motion_atol_m'],rtol=0)
                checks.append(dict(arm=m['arm'],training_seed=m['training_seed'],motion_id=mid,feature_max_abs=df,joint_max_abs_m=dj))
            del oldcache;gc.collect()
            write(DELIVERY/'parity.json',dict(status='passed',rows=checks,native_normalization_roundtrip_max_abs_m=roundtrip,
                backbone_parameter_sha256=base_digest,cache=receipt))
        write(RUN/f'stage{stage}/interface.json',dict(status='passed',backbone_parameter_sha256=base_digest,
            native_loading_report=model._publication_loading_report,text_cache=receipt))
        state['phase']='sampling';publish()
        jobs=[j for j in plan['jobs'] if j['stage']==stage]
        for ji,job in enumerate(jobs):
            state['active_model']=job['id'];rows=[]
            for index in job['indices']:
                check();ex=plan['examples'][index];mid=ex['motion_id'];item=data[mid];n=len(item['imu'])
                seed=addressed_seed(old['checkpoint']['sha256'],job['sampling_seed'],mid);start=time.monotonic()
                with torch.no_grad():
                    native,calls=sample(model,text(mid),empty,n,seed,tokens(item,job['training_seed']) if job['arm']=='motionlab_imu' else None,
                                        present=job['arm']=='motionlab_imu')
                    motion=dm.feats2joints(native)[0].cpu().numpy();native=native[0].cpu().numpy()
                assert calls==200 and np.isfinite(native).all() and np.isfinite(motion).all()
                normalized=convert_features(native,native_mean,native_std,mean,std)
                path=RUN/f'stage{stage}/predictions'/job['population']/(mid+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,native_motionlab263=native,normalized_humanml263=normalized.T[None,:,None],motion=motion[None],frame_mask=np.ones((1,n),bool))
                r=dict(arm=job['arm'],training_seed=job['training_seed'],sampling_seed=job['sampling_seed'],motion_id=mid,
                    input=ex['input'],source=artifact(path),checkpoint=job['checkpoint'],native_noise_seed=seed,
                    native_noise_group=f"motionlab-{job['sampling_seed']}-{mid}",native_text_feature_sha256=[array_sha(v) for v in cache[mid]],
                    metrics=motion_metrics(motion,item,mean,std),sampling_decode_metric_seconds=time.monotonic()-start,formal_test_admitted=False)
                rows.append(r);compact(OUT/'cases'/job['population']/(mid+'.json'),dict(motion=motion.tolist(),metrics=r['metrics'],provenance=r))
                state['samples']+=1;state['sampling_denoiser_calls']+=calls;publish()
            compact(OUT/'groups'/(job['id']+'.json'),dict(**job,rows=rows))
            if stage==1 and ji==3:
                state['phase']='first_numeric_and_browser';publish()
                commands=[('numeric',[sys.executable.replace('/rfmotion/','/itm/'),str(ROOT/'scripts/analyze_publication_test_motionlab_20261102_v2.py'),'--stage','1','--first']),
                    ('browser',['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_test_motionlab_20261102_v2.cjs'),str(DELIVERY/'first-browser'),'--kind','motionlab','--stage','1','--first'])]
                for name,command in commands:
                    with (RUN/('first-'+name+'.log')).open('x') as log:
                        subprocess.run(command,cwd=ROOT,env=os.environ,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
                write(DELIVERY/'first_delivery.json',dict(status='passed',numeric=artifact(DELIVERY/'first_numeric.json'),browser=artifact(DELIVERY/'first-browser/browser_check.json'),formal_test_admitted=False))
                state['phase']='sampling';publish()
        assert state['samples']==2048 and state['sampling_denoiser_calls']==409600
        assert parameter_digest(model)==base_digest
        state.update(status='completed',phase='completed');publish()
    except BaseException as e:
        state.update(status='failed',failure=dict(type=type(e).__name__,message=str(e)));write(RUN/f'stage{stage}/worker_status.json',state);raise


def execute():
    if RUN.exists():raise FileExistsError('Fresh identity required; no automatic retry')
    plan=read(PROTOCOL/'plan.json')
    for a in plan['expected_artifacts']:verify(a)
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    RUN.mkdir(parents=True);started=time.monotonic();completed=[]
    def publish(status,**extra):write(RUN/'queue_status.json',dict(status=status,completed_stages=completed,
        completed_samples=len(completed)*2048,total_samples=6144,elapsed_seconds=time.monotonic()-started,**extra))
    publish('running')
    try:
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for stage in [1,2,3]:
                remaining=6144-(stage-1)*2048
                required=plan['budget']['base_free_bytes']+remaining*plan['budget']['per_output_bound_bytes']+plan['budget']['delivery_reserve_bytes']
                assert shutil.disk_usage(ROOT).free>=required,'Storage reserve plus remaining outputs'
                target=RUN/f'stage{stage}';target.mkdir();deadline=min(started+plan['budget']['absolute_seconds'],time.monotonic()+plan['budget']['stage_seconds'])
                preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=target/'preflight')
                write(target/'execution.json',dict(plan=artifact(PROTOCOL/'plan.json'),deadline=deadline))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),
                    OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
                commands=[('worker',[plan['rfmotion_python'],str(Path(__file__).resolve()),'worker','--stage',str(stage)]),
                    ('numeric',[sys.executable,str(ROOT/'scripts/analyze_publication_test_motionlab_20261102_v2.py'),'--stage',str(stage)]),
                    ('browser',['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_test_motionlab_20261102_v2.cjs'),str(DELIVERY/f'stage{stage}-browser'),'--kind','motionlab','--stage',str(stage)])]
                for name,command in commands:
                    limit=deadline-time.monotonic();assert limit>0
                    with (target/(name+'.log')).open('x') as log:
                        p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                        write(target/(name+'-process.json'),dict(pid=p.pid,command=command))
                        try:code=p.wait(timeout=limit if name=='worker' else min(1200,limit))
                        except BaseException:p.kill();p.wait();raise
                    assert code==0,f'{name} failed at stage{stage}'
                assert read(DELIVERY/f'stage{stage}-browser/browser_check.json')['status']=='passed'
                write(DELIVERY/f'stage{stage}_delivery.json',dict(status='passed',numeric=artifact(DELIVERY/f'stage{stage}_numeric.json'),browser=artifact(DELIVERY/f'stage{stage}-browser/browser_check.json'),formal_test_admitted=False))
                completed.append(stage);publish('running')
            live=read(OUT/'live.json');live.update(status='completed',progress=None);write(OUT/'live.json',live)
            write(OUT/'completion_delivery.json',dict(status='passed',stages=[artifact(DELIVERY/f'stage{s}_delivery.json') for s in [1,2,3]],results=artifact(OUT/'results.json'),formal_test_admitted=False))
            publish('completed')
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));publish('failed',failure=failure)
        live=read(OUT/'live.json');live.update(status='failed',failure=failure);write(OUT/'live.json',live);raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','execute','worker']);p.add_argument('--stage',type=int,choices=[1,2,3]);a=p.parse_args()
    if a.action=='worker':worker(a.stage)
    else:globals()[a.action]()
