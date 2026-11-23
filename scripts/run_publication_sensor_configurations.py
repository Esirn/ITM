#!/usr/bin/env python3
"""Bounded probe, sensor retraining, complete157 comparison and review delivery."""
import argparse
import csv
import fcntl
import itertools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,array_sha
from run_expanded_canonical_training import write
from publication_sensor_metrics import SLOTS,sensor_metrics
from publication_sensor_references import augmented_metrics
from publication_injection_full_metrics_v2 import metric_mean,seed_aggregate,retrieval_scores,fid_low_rank
from publication_multimodality_metrics import bootstrap_means
from publication_head_fid_verification import covariance_support_fid
from analyze_head_condition_contribution import quality_proxy
from itm_contended_gpu_preflight import preflight_gpu

DATE='20261020';VERSION='v1'
OLD=ROOT/'docs/itm_rework/protocol/publication_head_reference_ablation_20261014_v1/plan.json'
FULL_OLD=ROOT/'docs/itm_rework/protocol/publication_head_full_20261014_v1/plan.json'
SEEDS=[20261012,20261013,20261014];SAMPLES=[20261112,20261113,20261114];ARMS=['wrists','head_wrists']


def paths(stage):
    return (ROOT/f'docs/itm_rework/protocol/publication_sensors_{stage}_{DATE}_{VERSION}',
        ROOT/f'outputs/itm_rework/method/publication_sensors_{stage}_authorized_{DATE}_{VERSION}',
        ROOT/f'outputs/itm_rework/analysis/publication-sensors-{stage}-{DATE}-{VERSION}')


def dependencies(old):
    names=['scripts/publication_sensor_metrics.py','scripts/publication_sensor_references.py',
        'scripts/run_publication_sensor_training.py','scripts/run_publication_sensor_full.py','scripts/run_publication_sensor_configurations.py',
        'scripts/mdm_ric_only_runtime.py','scripts/check_publication_sensors_frontend.cjs','tests/test_publication_sensor_configurations.py',
        'src/itm/demo/static/sensor-review.html','src/itm/demo/static/sensor-review.js',
        'outputs/itm_rework/protocol/publication_injection_ric_runtime_20261019_v2/receipt.json']
    return old['expected_artifacts']+[artifact(ROOT/p) for p in names]


def prepare(stage):
    protocol,run,public=paths(stage)
    if protocol.exists() or run.exists() or public.exists():raise FileExistsError('Fresh sensor experiment identity required')
    old=read(OLD);dataset=read(verify(old['dataset']));deps=dependencies(old)
    for a in deps+old['input_artifacts']:verify(a)
    assert dataset['sensor_configs']==SLOTS and dataset['data_counts']==dict(train=1280,val=157)
    if stage=='formal':assert read(paths('probe')[2]/'completion_delivery.json')['status']=='passed'
    updates=64 if stage=='probe' else 8000;checkpoints=[0,64] if stage=='probe' else list(range(0,8001,800))
    seeds=old['seeds'][:1] if stage=='probe' else old['seeds'];exposures=[]
    for s in seeds:
        rows=[json.loads(line) for line in verify(s['schedule']).read_text().splitlines()][:updates*16]
        assert len(rows)==updates*16
        exposures.append(dict(seed=s['seed'],sequences_per_config=len(rows),IMU_present_per_config=sum(r['imu_present'] for r in rows),
            text_present_per_config=sum(r['text_present'] for r in rows),actual_sensor_slots=SLOTS,
            active_exposures_per_sensor={config:{str(slot):sum(r['imu_present'] for r in rows) for slot in slots} for config,slots in SLOTS.items()},
            schedule_metadata='Historical sensor_config=head is an unused RNG-template label; actual sensor masks and update logs explicitly use the new configuration.'))
    count=len(checkpoints)
    plan=dict(version='publication-sensor-config-v1',stage=stage,dataset=old['dataset'],comparison_training_plan=artifact(OLD),
        common=old['common'],control_config=dict(old['control_config'],reference_mode='none'),seeds=seeds,sensor_slots=SLOTS,
        exposures=exposures,updates_per_arm=updates,epochs_per_arm=updates*16/1280,batch_size=16,
        checkpoint_updates=checkpoints,checkpoint_interval=64 if stage=='probe' else 800,
        optimizer=old['optimizer'],gradient_clip_norm=old['gradient_clip_norm'],objective=old['objective'],validation=old['validation'],
        validation_scope=old['validation_scope'],previews=old['previews'],preview_sampling_seed=old['preview_sampling_seed'],
        semantic_assets=old['semantic_assets'],mdm_root=old['mdm_root'],precision=old['precision'],
        counts_per_pair=dict(training_exposures=updates*16*2,validation_examples=count*1140*2,
            encoder_calls=updates*16*2+count*1140*2+(count-1)*8,mdm_training_calls=updates*16*2,
            mdm_validation_calls=count*1140*2,mdm_preview_calls=(count-1)*8000,caption_batches=23,caption_examples=1437,
            preview_samples=(count-1)*8,semantic_batches=1+(count-1)*2),
        queue_budget=dict(absolute_seconds=1200 if stage=='probe' else 21600,per_pair_seconds=1200 if stage=='probe' else 7200,
            memory_bytes=8*1024**3,first_failure_stop=True,automatic_failure_retry=False),
        preferred_gpu_uuid=old['preferred_gpu_uuid'],analysis_directory=str(public),expected_artifacts=deps,input_artifacts=old['input_artifacts'],
        scientific_limits=['Same1280train/157val; six-slot12D interface and train-only normalization reused, no data reconstruction.',
            'Only sensor availability changes: head[4],wrists[0,1],head+wrists[0,1,4]; same original initial weights, RNG schedules and optimizer updates.',
            'All8 additive adapters and temporal absolute encoder retained; each configuration8705024 trainable parameters, frozen MDM/CLIP, zero fixed adapter biases.',
            'New wrists/head+wrists train from original initialization; head weights/results reused. No head fine-tune initialization or continuation of probe64.',
            '100epoch/8000updates is the same development budget, not an optimality claim. Final weights selected by budget, no best checkpoint/sample.',
            'Nominal sequence and actual IMU-present exposures are reported per configuration and selected sensor, not summed as extra epochs.',
            'Always report fixed head and bilateral-wrist columns for every method, plus full-body metrics. Do not change joint denominator to make configs look comparable.',
            'Four-case training previews are diagnostics; full157x3-repeat evaluation follows separately in the bounded pipeline.',
            'Joint/contact/floor proxies are not calibrated real-device or sensor-mount closure. Source isolation is not subject/pretraining-unseen testing.',
            'Probe64 references historical update0 only; no equal-budget head64 claim. No automatic active-method or paper changes.'])
    protocol.mkdir(parents=True);public.mkdir(parents=True)
    # Audit the newly used slots, without recomputing/resampling any signals.
    maxima=dict(rotation_orthogonality=0.,rotation_determinant_error=0.,normalized_acceleration_error=0.)
    if stage=='probe':
        mu=np.asarray(dataset['normalization']['acceleration_mean']);sd=np.asarray(dataset['normalization']['acceleration_std'])
        for r in dataset['records']:
            with np.load(verify(r['input'])) as z:
                imu,acc,R=z['imu'],z['acceleration'],z['orientation']
                assert imu.shape==(r['frames'],6,12) and np.isfinite(imu).all()
                np.testing.assert_array_equal(imu[:,:,3:].reshape(R.shape),R)
                maxima['rotation_orthogonality']=max(maxima['rotation_orthogonality'],float(np.max(np.abs(R.swapaxes(-1,-2)@R-np.eye(3)))))
                maxima['rotation_determinant_error']=max(maxima['rotation_determinant_error'],float(np.max(np.abs(np.linalg.det(R)-1))))
                maxima['normalized_acceleration_error']=max(maxima['normalized_acceleration_error'],float(np.max(np.abs(imu[:,:,:3]-(acc-mu)/sd))))
        assert maxima['rotation_orthogonality']<2e-5 and maxima['rotation_determinant_error']<2e-5 and maxima['normalized_acceleration_error']<2e-4
        write(protocol/'sensor_input_audit.json',dict(status='passed',sources=1437,sensor_slots=SLOTS,maxima=maxima,signals_regenerated=False,normalization_refitted=False))
        plan['sensor_input_audit']=artifact(protocol/'sensor_input_audit.json')
    else:plan['sensor_input_audit']=read(paths('probe')[0]/'plan.json')['sensor_input_audit']
    write(protocol/'plan.json',plan)
    full=read(FULL_OLD)
    for r in old['previews']:
        gt=read(Path(full['analysis_directory'])/'GT'/(r['motion_id']+'.json'))
        with np.load(verify(r['input'])) as z:gt['wrists_acceleration']=z['acceleration'][:,:2].tolist()
        write(public/'GT'/(r['motion_id']+'.json'),gt)
    write(public/'live.json',dict(title='步骤19 · 单头／双腕／头＋双腕'+(' · 64更新核验' if stage=='probe' else ' · 同预算训练'),
        status='prepared',stage=stage,plan=artifact(protocol/'plan.json'),seeds=[s['seed'] for s in seeds],points=[],progress=None,
        previews=old['previews'],notes=plan['scientific_limits']))
    print(dict(stage=stage,updates=updates,seeds=len(seeds),new_sensor_configs=ARMS),flush=True)


def train_audit(planpath,run):
    plan=read(planpath);public=Path(plan['analysis_directory']);points=read(public/'live.json')['points'];validation=read(verify(plan['validation']));scalar=0;noise_checks=0
    assert len(points)==len(plan['seeds'])*len(plan['checkpoint_updates'])
    for s in plan['seeds']:
        directory=run/str(s['seed'])/'artifacts';state=read(run/str(s['seed'])/'worker_status.json')
        assert state['status']=='completed' and state['updates']=={a:plan['updates_per_arm'] for a in ARMS}
        init=read(directory/'initialization_check.json');assert init['paired_tensor_identity'] and init['frozen_bias'] and init['initial_encoder_and_adapters_identical']
        assert set(init['trainable_parameters'].values())=={8705024}
        old_logs=ROOT/'outputs/itm_rework/method/publication_head_reference_ablation_authorized_20261014_v1'/str(s['seed'])/'artifacts/absolute-updates.jsonl'
        original=[json.loads(line) for line in old_logs.read_text().splitlines()][:plan['updates_per_arm']]
        for arm in ARMS:
            values=[json.loads(line) for line in (directory/(arm+'-updates.jsonl')).read_text().splitlines()]
            assert len(values)==plan['updates_per_arm']
            for row,old in zip(values,original):
                assert row['sensor_config']==arm
                assert all(row[k]==old[k] for k in ['update','epoch','first_exposure','last_exposure','noise_sha256']);noise_checks+=16
            ckpt=torch.load(directory/arm/f"checkpoint-{plan['updates_per_arm']:04d}.pt",map_location='cpu',weights_only=True)
            assert ckpt['sensor_config']==arm and ckpt['sensor_slots']==SLOTS[arm] and ckpt['checkpoint_schema']=='publication-sensor-config-v1'
            assert ckpt['adapter_bias_frozen_zero'] and ckpt['frozen_parameters_verified'] and ckpt['plan']==artifact(planpath)
            assert all(not torch.count_nonzero(v) for k,v in ckpt['adapters'].items() if k.endswith('.bias'))
            assert any(torch.count_nonzero(v) for k,v in ckpt['adapters'].items() if k.endswith('.weight'))
    dataset=read(verify(plan['dataset']));mu,sd=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    for p in points:
        point=read(public/p['path']);assert point['sequence_exposures_per_arm']==p['update']*16
        for arm in ARMS:
            values=read(verify(point['validation'][arm]['rows']));assert len(values)==1140
            for actual,expected in zip(values,validation):assert all(actual[k]==v for k,v in expected.items())
            for split in ['train','val']:assert float(np.mean([r['mse'] for r in values if r['split']==split]))==point['validation'][arm][split]
            if p['update']==0:continue
            method=point['methods'][arm]
            for row,r in zip(method['rows'],plan['previews']):
                with np.load(verify(row['source'])) as z:motion=z['motion'][0];gt=z['gt'][0];assert z['frame_mask'].all()
                with np.load(verify(r['input'])) as z:np.testing.assert_array_equal(gt,z['gt']);contact=np.rint((z['motion']*sd+mu)[:,-4:]).astype(bool)
                metrics=sensor_metrics(motion,gt);metrics.update(quality_proxy(motion,contact))
                for k,v in metrics.items():assert row['metrics'][k]==v;scalar+=1
                page=read(public/method['case_directory']/(row['motion_id']+'.json'));np.testing.assert_array_equal(page['motion'],motion.astype(np.float64));assert page['metrics']==row['metrics']
    write(public/'numeric_audit.json',dict(status='passed',plan=artifact(planpath),new_models=len(plan['seeds'])*2,
        source_previews_per_point=4,scalar_replays=scalar,training_noise_arrays_checked=noise_checks,parameter_count=8705024,active_method_changed=False))


def full_prepare():
    protocol,run,public=paths('full');training,trainrun,trainpublic=paths('formal');old=read(FULL_OLD);train=read(training/'plan.json')
    assert read(trainpublic/'completion_delivery.json')['status']=='passed'
    if protocol.exists() or public.exists() or run.exists():raise FileExistsError('Fresh full identity required')
    protocol.mkdir(parents=True);public.mkdir(parents=True);dataset=read(verify(old['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    jobs=[dict(id=f'{arm}-{seed}-{sample}',arm=arm,training_seed=seed,sampling_seed=sample,
        checkpoint=artifact(trainrun/str(seed)/'artifacts'/arm/'checkpoint-8000.pt')) for sample in SAMPLES for seed in SEEDS for arm in ARMS]
    reused=[]
    for r in old['examples']:
        gt=read(Path(old['analysis_directory'])/'GT'/(r['motion_id']+'.json'))
        with np.load(verify(r['input'])) as z:gt['wrists_acceleration']=z['acceleration'][:,:2].tolist()
        write(public/'GT'/(r['motion_id']+'.json'),gt)
    for job in old['jobs']:
        if job['arm'] not in ['absolute','MDM']:continue
        path=ROOT/'outputs/itm_rework/method/publication_head_full_authorized_20261014_v1'/job['id']/'artifacts/pass.json';p=read(path)
        arm='head' if p['arm']=='absolute' else 'MDM';jid=f'{arm}-{p["training_seed"] or 0}-{p["sampling_seed"]}';rows=[]
        for row,r in zip(p['rows'],old['examples']):
            with np.load(verify(r['input'])) as z:gt=z['gt'].copy();contact=np.rint((z['motion']*std+mean)[:,-4:]).astype(bool)
            motion,metrics=augmented_metrics(row,gt,contact);item=dict(row,arm=arm,metrics=metrics,historical_result=artifact(path));rows.append(item)
            write(public/'cases'/jid/(r['motion_id']+'.json'),dict(motion=motion.tolist(),metrics=metrics,provenance=item))
        result=dict(p,id=jid,arm=arm,rows=rows,case_directory='cases/'+jid,metrics=metric_mean([r['metrics'] for r in rows]),subgroups={},reused=True)
        for key in ['FID_fullbody','Diversity_150pairs']:result['metrics'][key]=p['metrics'][key]
        write(public/'passes'/(jid+'.json'),result);reused.append(dict(id=jid,result=artifact(public/'passes'/(jid+'.json')),historical_result=artifact(path)))
    plan=dict(version='publication-sensors-full-v1',dataset=old['dataset'],common=old['common'],semantic_assets=old['semantic_assets'],mdm_root=old['mdm_root'],
        training_plan=artifact(training/'plan.json'),training_run=str(trainrun),examples=old['examples'],jobs=jobs,reused_passes=reused,
        training_seeds=SEEDS,sampling_seeds=SAMPLES,sampling=old['sampling'],retrieval=old['retrieval'],diversity=old['diversity'],subgroups=old['subgroups'],
        analysis_directory=str(public),preferred_gpu_uuid=old['preferred_gpu_uuid'],expected_artifacts=train['expected_artifacts'],
        budget=dict(samples=2826,reused_samples=1884,comparison_samples=4710,jobs=18,absolute_seconds=21600,per_job_seconds=2700,
            memory_bytes=8*1024**3,first_failure_stop=True,automatic_failure_retry=False),scientific_limits=train['scientific_limits']+[
                'Full common157 sources,3 training seeds,3 sampling repeats. Head-only/MDM reused exactly with fresh wrist metrics. Low-input subgroups inherited from head input, not wrist-static categories.'])
    write(protocol/'plan.json',plan)
    passes=[read(verify(r['result'])) for r in reused]
    write(public/'live.json',dict(title='步骤19 · 三传感器配置完整157val比较',status='prepared',stage='full',plan=artifact(protocol/'plan.json'),examples=old['examples'],
        training_seeds=SEEDS,sampling_seeds=SAMPLES,passes=len(passes),completed_samples=0,total_samples=2826,reused_samples=1884,summary=seed_aggregate(passes),progress=None,notes=plan['scientific_limits']))


def full_audit(planpath,run):
    plan=read(planpath);public=Path(plan['analysis_directory']);passes=[read(p) for p in sorted((public/'passes').glob('*.json'))]
    assert len(passes)==30;dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    inputs={}
    for r in plan['examples']:
        with np.load(verify(r['input'])) as z:inputs[r['motion_id']]=(z['gt'].copy(),np.rint((z['motion']*std+mean)[:,-4:]).astype(bool))
    scalars=0;noise={};FID=[];groups={}
    for p in passes:
        assert len(p['rows'])==157
        for row in p['rows']:
            with np.load(verify(row['source'])) as z:motion=z['motion'][0];assert z['frame_mask'].all()
            gt,contacts=inputs[row['motion_id']];values=sensor_metrics(motion,gt);values.update(quality_proxy(motion,contacts))
            for k,v in values.items():
                if v is None:assert row['metrics'][k] is None
                else:assert np.isclose(v,row['metrics'][k],atol=1e-10,rtol=1e-10);scalars+=1
            page=read(public/p['case_directory']/(row['motion_id']+'.json'));np.testing.assert_array_equal(page['motion'],motion.astype(np.float64));assert page['metrics']==row['metrics']
            key=(p['sampling_seed'],row['motion_id']);address=row['random_plans'][0]['random_plan_id']
            if key in noise:assert noise[key]==address
            noise[key]=address;groups.setdefault((p['arm'],row['motion_id']),[]).append(row['metrics'])
        with np.load(verify(p['embeddings'])) as z:
            value,details=covariance_support_fid(z['GT'],z['generated']);assert abs(value-p['metrics']['FID_fullbody']['mean'])<1e-7
            scores,ranks=retrieval_scores(z['text'],z['generated'],plan['retrieval']['groups'])
            np.testing.assert_allclose(scores,[r['metrics']['matching_score'] for r in p['rows']],atol=1e-10,rtol=1e-10)
            FID.append(dict(job=p['id'],value=value,details=details))
    assert len(noise)==471
    states=[read(run/j['id']/'worker_status.json') for j in plan['jobs']]
    assert sum(s['samples'] for s in states)==2826 and sum(s['mdm_calls'] for s in states)==2826000
    summary=seed_aggregate(passes);write(public/'summary.json',dict(status='completed',summary=summary,scientific_limits=plan['scientific_limits']))
    effects={}
    for arm in ARMS:
        effects[arm+'_minus_head']={}
        for key in ['head_observed_relative_position_mean_m','wrists_observed_relative_position_mean_m','head_observed_relative_velocity_RMSE_m_s',
            'wrists_observed_relative_velocity_RMSE_m_s','root_relative_MPJPE_m','matching_score','floor_penetration_mean_proxy_m']:
            values=[np.mean([r[key] for r in groups[(arm,mid)]])-np.mean([r[key] for r in groups[('head',mid)]]) for mid in [r['motion_id'] for r in plan['examples']]]
            effects[arm+'_minus_head'][key]=dict(mean_difference=float(np.mean(values)),source_bootstrap95CI=bootstrap_means(values,seed=20261020),sources=157)
    write(public/'paired_sources.json',dict(status='passed',effects=effects,source_resamples=2000))
    write(public/'audit.json',dict(status='passed',plan=artifact(planpath),new_samples=2826,reused_samples=1884,comparison_samples=4710,scalar_replays=scalars,
        independent_FID=FID,noise_groups=471,historical_preview_parity=[p['parity'] for p in passes if p['arm'] in ARMS and p['sampling_seed']==SAMPLES[0]],training_updates=0,formal_test=False))
    with (public/'per_sample.csv').open('w') as stream:
        keys=sorted(passes[0]['rows'][0]['metrics']);w=csv.DictWriter(stream,fieldnames=['arm','training_seed','sampling_seed','motion_id']+keys);w.writeheader()
        for p in passes:
            for row in p['rows']:w.writerow(dict(arm=p['arm'],training_seed=p['training_seed'],sampling_seed=p['sampling_seed'],motion_id=row['motion_id'],**row['metrics']))


def execute_stage(stage):
    protocol,run,public=paths(stage);planpath=protocol/'plan.json';plan=read(planpath)
    if run.exists():raise FileExistsError(run)
    run.mkdir(parents=True);start=time.monotonic();limit=plan['budget' if stage=='full' else 'queue_budget']['absolute_seconds'];deadline=start+limit;completed=[]
    jobs=plan['jobs'] if stage=='full' else [dict(id=str(s['seed']),seed=s['seed']) for s in plan['seeds']]
    try:
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for job in jobs:
                target=run/job['id'];target.mkdir();cap=2700 if stage=='full' else plan['queue_budget']['per_pair_seconds']
                context=dict(plan=artifact(planpath),gpu_uuid=plan['preferred_gpu_uuid'],status_path=str(target/'worker_status.json'),
                    deadline_monotonic=min(deadline,time.monotonic()+cap),baseline_required=False)
                if stage=='full':context.update(job=job,previous_samples=len(completed)*157)
                else:context['seed']=job['seed']
                write(target/'execution.json',context)
                def check():
                    if time.monotonic()>=context['deadline_monotonic']:raise TimeoutError('Stage deadline')
                preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=target/'preflight',check=check)
                worker='run_publication_sensor_full.py' if stage=='full' else 'run_publication_sensor_training.py'
                command=[sys.executable,str(ROOT/'scripts'/worker),'--plan',str(planpath),'--context',str(target/'execution.json'),'--output',str(target/'artifacts')]
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
                with (target/'worker.log').open('x') as log:
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);write(target/'process.json',dict(pid=child.pid,command=command))
                    try:code=child.wait(timeout=max(.01,context['deadline_monotonic']-time.monotonic()))
                    except BaseException:child.kill();child.wait();raise
                assert code==0 and read(target/'worker_status.json')['status']=='completed',f'{stage}/{job["id"]} failed:{code}'
                completed.append(job['id'])
                if stage=='full':
                    passes=[read(p) for p in sorted((public/'passes').glob('*.json'))];live=read(public/'live.json');live.update(summary=seed_aggregate(passes),passes=len(passes));write(public/'live.json',live)
                write(run/'queue_status.json',dict(status='running',completed_jobs=completed,elapsed_seconds=time.monotonic()-start))
            if stage=='full':full_audit(planpath,run)
            else:train_audit(planpath,run)
            delivery=ROOT/f'outputs/itm_rework/protocol/publication_sensors_{stage}_delivery_{DATE}_{VERSION}';delivery.mkdir(parents=True)
            with (delivery/'browser.log').open('x') as log:subprocess.run(['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_sensors_frontend.cjs'),str(delivery/'browser'),'--stage',stage],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
            write(public/'completion_delivery.json',dict(status='passed',browser=artifact(delivery/'browser/browser_check.json'),numeric=artifact(public/('audit.json' if stage=='full' else 'numeric_audit.json'))))
            live=read(public/'live.json');live.update(status='completed',progress=None);write(public/'live.json',live)
            write(run/'queue_status.json',dict(status='completed',completed_jobs=completed,elapsed_seconds=time.monotonic()-start))
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));write(run/'queue_status.json',dict(status='failed',failure=failure,completed_jobs=completed))
        live=read(public/'live.json');live.update(status='failed',failure=failure);write(public/'live.json',live);raise


def pipeline():
    out=ROOT/f'outputs/itm_rework/analysis/publication-sensors-pipeline-{DATE}-{VERSION}'
    if out.exists():raise FileExistsError(out)
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    out.mkdir(parents=True);start=time.monotonic();deadline=start+50400;status=dict(status='running',phase='probe',stages=[],budget_seconds=50400,automatic_failure_retry=False)
    try:
        for stage in ['probe','formal','full']:
            status['phase']=stage;write(out/'status.json',status)
            before=time.monotonic()
            if stage=='formal':prepare('formal')
            if stage=='full':full_prepare()
            command=[sys.executable,str(Path(__file__).resolve()),'execute','--stage',stage]
            with (out/(stage+'.log')).open('x') as log:
                child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                status['active_pid']=child.pid;write(out/'status.json',status)
                try:code=child.wait(timeout=max(.01,deadline-time.monotonic()))
                except BaseException:
                    os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=15);raise
            if code:raise RuntimeError(f'Stage {stage} failed:{code}')
            status['stages'].append(dict(stage=stage,elapsed_seconds=time.monotonic()-before));status['elapsed_seconds']=time.monotonic()-start;write(out/'status.json',status)
        status.update(status='completed',phase='completed',active_method_changed=False);write(out/'status.json',status)
    except BaseException as e:status.update(status='failed',failure=dict(type=type(e).__name__,message=str(e)),elapsed_seconds=time.monotonic()-start);write(out/'status.json',status);raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','execute','pipeline']);p.add_argument('--stage',choices=['probe','formal','full'],default='probe');a=p.parse_args()
    if a.action=='prepare':prepare(a.stage)
    elif a.action=='execute':execute_stage(a.stage)
    else:pipeline()
