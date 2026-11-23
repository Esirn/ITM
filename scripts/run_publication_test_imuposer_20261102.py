#!/usr/bin/env python3
"""Official IMUPoser architecture, frozen final weights on512 sources, pose-only."""
import argparse
import fcntl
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
from itm.models.publication_imuposer import load_official,head_features,pose_metrics
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from baseline_test_common_20261102 import summarize,source_effects,unique_artifacts
from itm_contended_gpu_preflight import preflight_gpu

PROTOCOL=ROOT/'docs/itm_rework/protocol/publication_test_imuposer_20261102_v1'
RUN=ROOT/'outputs/itm_rework/method/publication_test_imuposer_authorized_20261102_v1'
OUT=ROOT/'outputs/itm_rework/analysis/publication-test-imuposer-20261102-v1'
DELIVERY=ROOT/'outputs/itm_rework/protocol/publication_test_imuposer_20261102_v1'
SCIENCE=ROOT/'docs/itm_rework/protocol/publication_test_main_20261021_v1/plan.json'
TRAIN=ROOT/'docs/itm_rework/protocol/publication_imuposer_formal_20261017_v2/plan.json'
OLD=ROOT/'outputs/itm_rework/method/publication_imuposer_formal_authorized_20261017_v2'
REFERENCE=ROOT/'outputs/itm_rework/analysis/publication-test-direct-results-20261023-v2'
SEEDS=[20261012,20261013,20261014]
KEYS=['observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s',
      'root_relative_MPJPE_m','observed_relative_jerk_mean_m_s3','local_rotation_mean_error_deg']


def prepare():
    assert not any(p.exists() for p in [PROTOCOL,RUN,OUT,DELIVERY])
    science,train=read(SCIENCE),read(TRAIN)
    assert read(REFERENCE/'completion_delivery.json')['status']=='passed'
    base=read(ROOT/'outputs/itm_rework/analysis/publication-test-main-20261021-v1/live.json')
    models=[]
    olddata=read(verify(train['dataset']));by_id={r['motion_id']:r for r in olddata['records']}
    parity_ids=['001539','002137','014437','012696']
    for seed in SEEDS:
        checkpoint=artifact(OLD/str(seed)/'artifacts/checkpoints/8000.pt')
        state=torch.load(verify(checkpoint),map_location='cpu',weights_only=True)
        assert state['updates']==8000 and state['seed']==seed and state['plan']==artifact(TRAIN)
        assert state['dataset']==train['dataset'] and state['root_translation'] is False
        models.append(dict(arm='imuposer',training_seed=seed,sampling_seed=0,id=f'imuposer-{seed}-0',checkpoint=checkpoint,
            parity=[dict(motion_id=mid,input=by_id[mid]['input'],source=artifact(OLD/str(seed)/'artifacts/final/8000'/(mid+'.npz'))) for mid in parity_ids]))
    deps=train['expected_artifacts']+[artifact(p) for p in [Path(__file__),SCIENCE,TRAIN,
        ROOT/'scripts/baseline_test_common_20261102.py',ROOT/'src/itm/models/publication_imuposer.py',
        ROOT/'src/itm/demo/static/test-baselines-20261102.js',ROOT/'src/itm/demo/static/test-imuposer-20261102.html',
        ROOT/'scripts/check_publication_test_baselines_20261102.cjs',ROOT/'tests/test_baseline_test_common_20261102.py',
        REFERENCE/'completion_delivery.json',REFERENCE/'results.json']]
    deps += [m['checkpoint'] for m in models]+[p[k] for m in models for p in m['parity'] for k in ['input','source']]
    deps=unique_artifacts(deps)
    for a in deps:verify(a)
    plan=dict(version='publication-test-imuposer-20261102-v1',scientific_plan=artifact(SCIENCE),training_plan=artifact(TRAIN),
        dataset=science['dataset'],examples=science['examples'],models=models,snapshot_directory=train['snapshot_directory'],
        body_asset=train['body_asset'],reference=artifact(REFERENCE/'results.json'),expected_artifacts=deps,
        preferred_gpu_uuid=science['preferred_gpu_uuid'],training_seeds=SEEDS,
        parity=dict(rotation6D_atol=1e-6,motion_atol_m=2e-5),
        budget=dict(samples=1536,worker_seconds=1800,total_seconds=5400,memory_bytes=6*1024**3,
                    minimum_free_bytes=12*1024**3,training_updates=0,first_failure_stop=True,automatic_failure_retry=False),
        formal_test_admitted=False)
    notes=[
        'Same512 frozen source/caption/time identities and original train-only normalization; no new training, source filtering or parameter selection.',
        'Three previously fixed8000-update IMUPoser weights, one deterministic prediction per source/seed. No caption or GT root/shape supplied to inference.',
        'Official12D head input is world acceleration/30 plus orientation; mean maleSMPL decoder. All methods centered on pelvisXYZ each frame.',
        'World translation, contact/floor, Matching and full-bodyFID unsupported for IMUPoser; no GT root filling.',
        'Same512 source means. Generative references keep three training seeds/three draws; deterministic predictions not copied into extra draws.',
        'Human semantic review pending; source isolation does not certify cross-subject or pretraining-unseen evaluation.']
    for p in [PROTOCOL,OUT,DELIVERY]:p.mkdir(parents=True)
    write(PROTOCOL/'plan.json',plan)
    refs=read(REFERENCE/'results.json');rows=[r for r in refs['rows'] if r['arm']!='GT']
    write(OUT/'live.json',dict(title='512来源 · 官方IMUPoser架构适配与共同姿态对比',status='prepared',plan=artifact(PROTOCOL/'plan.json'),
        examples=science['examples'],initial_source=base['initial_source'],first_group_ids=base['first_group_ids'],training_seeds=SEEDS,
        sampling_seeds=science['sampling_seeds'],completed_samples=0,total_samples=1536,summary=summarize(rows),population_metrics={},effects={},
        summary_scope='同512来源；生成方法先平均三采样，再汇总训练种子。IMUPoser与直接模型每种子一次确定性预测。所有显示均骨盆XYZ居中，不能判断世界位移。',notes=notes,progress=None))
    print(json.dumps(dict(status='prepared',models=3,predictions=1536,frozen_dependencies=len(deps))),flush=True)


def worker():
    plan=read(PROTOCOL/'plan.json');ctx=read(RUN/'execution.json')
    assert ctx['plan']==artifact(PROTOCOL/'plan.json') and os.environ['CUDA_VISIBLE_DEVICES']==plan['preferred_gpu_uuid']
    for a in plan['expected_artifacts']:verify(a)
    start=time.monotonic();state=dict(status='running',phase='loading',predictions=0,model_forwards=0,training_updates=0)
    def check():
        if time.monotonic()>ctx['deadline']:raise TimeoutError('IMUPoser test deadline')
        if torch.cuda.is_initialized() and torch.cuda.max_memory_allocated()>plan['budget']['memory_bytes']:raise MemoryError('Allocation cap')
    def publish():
        check();state.update(elapsed_seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated())
        write(RUN/'worker_status.json',state);live=read(OUT/'live.json');live.update(status='running',progress=state,completed_samples=state['predictions']);write(OUT/'live.json',live)
    try:
        torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats();torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        RNN,math,body=load_official(plan['snapshot_directory'],verify(plan['body_asset']),'cuda:0')
        items={}
        for r in plan['examples']:
            with np.load(verify(r['input'])) as z:
                items[r['motion_id']]=dict(features=head_features(z['acceleration'],z['orientation']),gt=z['gt'].copy(),rotation=z['canonical_local_rotation'].copy())
        parities=[]
        for entry in plan['models']:
            model=RNN(12,144,512).cuda().eval();payload=torch.load(verify(entry['checkpoint']),map_location='cpu',weights_only=True)
            model.load_state_dict(payload['state_dict'],strict=True);state.update(active_model=entry['id'],phase='parity');publish()
            def forward(features):
                check();state['model_forwards']+=1
                with torch.inference_mode():
                    pose=model(torch.from_numpy(features[None]).cuda(),torch.tensor([len(features)]))[0][0]
                    rotation=math.r6d_to_rotation_matrix(pose).reshape(-1,24,3,3)
                    joints=body.forward_kinematics(rotation)[1][:,:22];joints=joints-joints[:,:1]
                assert torch.isfinite(pose).all() and torch.isfinite(joints).all()
                return pose.cpu().numpy(),rotation.cpu().numpy(),joints.cpu().numpy()
            for old in entry['parity']:
                with np.load(verify(old['input'])) as z:features=head_features(z['acceleration'],z['orientation'])
                p,r,j=forward(features)
                with np.load(verify(old['source'])) as z:
                    dp=float(np.abs(p-z['rotation6D']).max());dj=float(np.abs(j[None]-z['motion']).max())
                    np.testing.assert_allclose(p,z['rotation6D'],atol=plan['parity']['rotation6D_atol'],rtol=0)
                    np.testing.assert_allclose(j[None],z['motion'],atol=plan['parity']['motion_atol_m'],rtol=0)
                parities.append(dict(model=entry['id'],motion_id=old['motion_id'],rotation6D_max_error=dp,motion_max_error_m=dj))
            write(DELIVERY/'parity.json',dict(status='passed',rows=parities))
            rows=[];state['phase']='prediction'
            for ex in plan['examples']:
                mid=ex['motion_id'];item=items[mid];pose,rotation,motion=forward(item['features'])
                assert not np.abs(motion[:,0]).max()
                path=RUN/'predictions'/entry['id']/(mid+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,rotation6D=pose,local_rotation=rotation,motion=motion[None],frame_mask=np.ones((1,len(motion)),bool))
                row=dict(arm='imuposer',training_seed=entry['training_seed'],sampling_seed=0,motion_id=mid,input=ex['input'],checkpoint=entry['checkpoint'],
                    source=artifact(path),input_feature_sha256=array_sha(item['features']),metrics=pose_metrics(motion,item['gt'],rotation,item['rotation']),
                    deterministic=True,GT_translation_used=False,source_shape_used=False,mean_shape_decoder=True,formal_test_admitted=False)
                rows.append(row);compact(OUT/'cases'/entry['id']/(mid+'.json'),dict(motion=motion.tolist(),metrics=row['metrics'],provenance=row))
                state['predictions']+=1
                if state['predictions']%32==0:publish()
            write(OUT/'passes'/(entry['id']+'.json'),dict(**entry,rows=rows))
            del model
        assert state['predictions']==1536 and state['model_forwards']==1548 and len(parities)==12
        state.update(status='completed',phase='completed');publish()
    except BaseException as e:
        state.update(status='failed',failure=dict(type=type(e).__name__,message=str(e)));write(RUN/'worker_status.json',state);raise


def analyze():
    plan=read(PROTOCOL/'plan.json');_,math,body=load_official(plan['snapshot_directory'],verify(plan['body_asset']),'cpu');torch.set_num_threads(2)
    refs=read(verify(plan['reference']));reference=[r for r in refs['rows'] if r['arm']!='GT'];rows=[];scalar=0;fkmax=0.;rotmax=0.
    for entry in plan['models']:
        passed=read(OUT/'passes'/(entry['id']+'.json'));assert len(passed['rows'])==512
        for r in passed['rows']:
            with np.load(verify(r['source'])) as z:motion=z['motion'][0];pose=z['rotation6D'];rot=z['local_rotation'];assert z['frame_mask'].all()
            with np.load(verify(r['input'])) as z:
                metrics=pose_metrics(motion,z['gt'],rot,z['canonical_local_rotation']);assert array_sha(head_features(z['acceleration'],z['orientation']))==r['input_feature_sha256']
            with torch.inference_mode():
                R=math.r6d_to_rotation_matrix(torch.from_numpy(pose)).reshape(-1,24,3,3)
                j=body.forward_kinematics(R)[1][:,:22].numpy();j-=j[:,:1]
            fkmax=max(fkmax,float(np.abs(j-motion).max()));rotmax=max(rotmax,float(np.abs(R.numpy()-rot).max()))
            assert fkmax<2e-5 and rotmax<2e-5 and not r['GT_translation_used'] and not r['source_shape_used']
            for k,v in metrics.items():
                if v is None:assert r['metrics'][k] is None
                else:np.testing.assert_allclose(v,r['metrics'][k],atol=1e-12,rtol=1e-12);scalar+=1
            page=read(OUT/'cases'/entry['id']/(r['motion_id']+'.json'));np.testing.assert_array_equal(page['motion'],motion);assert page['metrics']==metrics
            rows.append(dict(arm='imuposer',training_seed=r['training_seed'],sampling_seed=0,motion_id=r['motion_id'],metrics=metrics))
    assert len(rows)==1536 and scalar==23040
    allrows=reference+rows;summary=summarize(allrows);effects=source_effects(allrows,[('imuposer',a) for a in ['MDM','absolute','controlnet','simple_text_imu','simple_imu_only']],KEYS)
    write(OUT/'results.json',dict(status='completed_pose_only_provisional',sources=512,deterministic_predictions=1536,summary=summary,
        rows=rows,effects=effects,formal_test_admitted=False,world_and_semantic_scores_filled=False,source_bootstrap_resamples=2000))
    live=read(OUT/'live.json');live.update(status='checking',progress=None,completed_samples=1536,summary=summary,effects=effects);write(OUT/'live.json',live)
    write(DELIVERY/'numeric_delivery.json',dict(status='passed',predictions=1536,sources=512,scalar_metric_replays=scalar,
        independent_mean_shape_FK_max_abs_m=fkmax,independent_rotation_max_abs=rotmax,parity=artifact(DELIVERY/'parity.json'),results=artifact(OUT/'results.json'),
        world_or_GT_root_filled=False,model_forwards_for_audit=0,training_updates=0,formal_test_admitted=False))
    print(json.dumps(dict(status='passed',predictions=1536,scalar_replays=scalar,imuposer_summary=next(r for r in summary if r['arm']=='imuposer'))),flush=True)


def execute():
    if RUN.exists():raise FileExistsError('New identity required; no automatic retry')
    plan=read(PROTOCOL/'plan.json')
    for a in plan['expected_artifacts']:verify(a)
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    assert shutil.disk_usage(ROOT).free>=plan['budget']['minimum_free_bytes']
    RUN.mkdir(parents=True);started=time.monotonic();done=[]
    def publish(status,**extra):write(RUN/'queue_status.json',dict(status=status,completed=done,elapsed_seconds=time.monotonic()-started,**extra))
    publish('running')
    try:
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=RUN/'preflight')
            write(RUN/'execution.json',dict(plan=artifact(PROTOCOL/'plan.json'),deadline=started+plan['budget']['worker_seconds']))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),
                OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            steps=[('worker',[sys.executable,str(Path(__file__).resolve()),'worker']),('numeric',[sys.executable,str(Path(__file__).resolve()),'analyze']),
                ('browser',['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_test_baselines_20261102.cjs'),str(DELIVERY/'browser'),'--kind','imuposer','--stage','1'])]
            for name,command in steps:
                remaining=plan['budget']['total_seconds']-(time.monotonic()-started);assert remaining>0
                with (RUN/(name+'.log')).open('x') as log:
                    subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(1800,remaining))
                done.append(name);publish('running')
            assert read(DELIVERY/'browser/browser_check.json')['status']=='passed'
            write(OUT/'completion_delivery.json',dict(status='passed',numeric=artifact(DELIVERY/'numeric_delivery.json'),browser=artifact(DELIVERY/'browser/browser_check.json'),formal_test_admitted=False))
            live=read(OUT/'live.json');live.update(status='completed',progress=None);write(OUT/'live.json',live);publish('completed')
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));publish('failed',failure=failure)
        live=read(OUT/'live.json');live.update(status='failed',failure=failure);write(OUT/'live.json',live);raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','execute','worker','analyze']);a=p.parse_args()
    globals()[a.action]()
