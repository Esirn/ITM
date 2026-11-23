#!/usr/bin/env python3
"""Frozen-copy candidate condition contribution:18 jobs,2340 new outputs."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch

from itm.models.mdm_correction import ROOT,artifact,verify,read,encode_control,array_sha
from itm.models.mdm_imu_control import make_text_imu_guidance_model
from itm.models.mdm_controlnet_baseline import convert_loaded_model
from itm.models.mdm_sampling import sample_addressed_ddpm
from itm.metrics.canonical_b0 import evaluate_motion
from itm.metrics.sensor_relative import evaluate_sensor_relative
from publication_head_full_metrics import retrieval_groups
from publication_condition_metrics import donor_map,alter_inputs,population,aggregate_conditions
from run_publication_head_full import FullGuard,co_embeddings
from run_mdm_correction_worker import load_model,batch_inputs
from run_expanded_canonical_training import write
from evaluate_head_semantics import load_evaluator
from analyze_head_condition_contribution import quality_proxy
from itm_contended_gpu_preflight import preflight_gpu

BASE=ROOT/'docs/itm_rework/protocol/publication_frozen_copy_full_20261016_v1/plan.json'
BASE_RUN=ROOT/'outputs/itm_rework/method/publication_frozen_copy_full_authorized_20261016_v1'
ANALYSIS=ROOT/'outputs/itm_rework/analysis/publication-frozen-copy-conditions-20261016-v1'


def reference_population(plan,rows,embedding_artifact,subset):
    with np.load(verify(embedding_artifact)) as z:
        ids=z['ids'].tolist();idx=[ids.index(mid) for mid in subset]
        selected=[next(r for r in rows if r['motion_id']==mid) for mid in subset]
        return population(selected,z['text'][idx],z['generated'][idx],z['GT'][idx],plan['common_retrieval'],20261217)


def reference_artifact(base,condition,seed,sample):
    if condition=='paired':
        job=next(j for j in base['jobs'] if j['training_seed']==seed and j['sampling_seed']==sample)
        assert job['arm']=='frozen_copy'
        return artifact(BASE_RUN/job['id']/'artifacts/pass.json')
    if condition=='imu_off':
        return next(r['result'] for r in base['reused_passes'] if r['arm']=='MDM' and r['sampling_seed']==sample)
    raise ValueError('Only paired candidate and frozen MDM references may be reused')


def prepare(output):
    if output.exists() or ANALYSIS.exists():raise FileExistsError('Fresh condition identity required')
    base=read(BASE);delivery=Path(base['analysis_directory'])/'completion_delivery.json'
    assert read(delivery)['status']=='passed'
    registry_path=ROOT/'docs/itm_rework/protocol/ACTIVE_HEAD_METHOD_20261015.json'
    mapping,excluded=donor_map(base['examples']);assert len(mapping)==103 and len(excluded)==54
    records={r['motion_id']:r for r in base['examples']}
    for mid,donor in mapping.items():
        with np.load(verify(records[mid]['input'])) as a,np.load(verify(records[donor]['input'])) as b:
            assert np.array_equal(a['timestamps'],b['timestamps']) and a['imu'].shape==b['imu'].shape
            assert not np.array_equal(a['imu'][:,4],b['imu'][:,4])
    jobs=[]
    for sample in base['sampling_seeds']:
        for seed in base['training_seeds']:
            prior_job=next(j for j in base['jobs'] if j['training_seed']==seed and j['sampling_seed']==sample)
            for condition in ('text_off','imu_mismatch'):
                mids=sorted(records) if condition=='text_off' else sorted(mapping)
                jobs.append(dict(id=f'{condition}-{seed}-{sample}',condition=condition,training_seed=seed,sampling_seed=sample,
                    checkpoint=prior_job['checkpoint'],motion_ids=mids,samples=len(mids)))
    expected=base['expected_artifacts']+[artifact(p) for p in (BASE,delivery,registry_path,Path(__file__),
        ROOT/'scripts/publication_condition_metrics.py',ROOT/'tests/test_publication_frozen_copy_conditions.py',
        ROOT/'scripts/observe_publication_frozen_copy_conditions.py',ROOT/'scripts/run_frozen_copy_conditions_pipeline.py',
        ROOT/'scripts/check_publication_frozen_copy_conditions_frontend.cjs',
        ROOT/'src/itm/demo/static/frozen-copy-condition-review.html',ROOT/'src/itm/demo/static/frozen-copy-condition-review.js')]
    expected += [j['checkpoint'] for j in jobs]
    reused=[]
    plan=dict(version='publication-frozen-copy-conditions-v1',base_plan=artifact(BASE),candidate_full_delivery=artifact(delivery),
        unchanged_active_registry=artifact(registry_path),candidate_automatically_adopted=False,dataset=base['dataset'],
        common=base['common'],semantic_assets=base['semantic_assets'],mdm_root=base['mdm_root'],examples=base['examples'],jobs=jobs,
        training_seeds=base['training_seeds'],sampling_seeds=base['sampling_seeds'],donors=mapping,excluded_mismatch=excluded,
        common_ids=sorted(mapping),common_retrieval=retrieval_groups(103,20261216),full_retrieval=base['retrieval']['groups'],
        comparison='Frozen-copy final8000. All157 text-off; exact-duration103 mismatch. All4 conditions on common103.',
        reused_IMU_off='Strict presence gates suppress all copied-branch injections; same frozen MDM/CLIP. Reuse3 MDM repeats, not9 independent trained models.',
        source_selection='Reuse the prior ID-hash donor permutation within exact-duration buckets; no output-dependent source selection.',
        sampling=base['sampling'],analysis_directory=str(ANALYSIS),preferred_gpu_uuid=base['preferred_gpu_uuid'],expected_artifacts=expected,
        reference_roots=dict(paired='/analysis-assets/publication-frozen-copy-full-20261016-v1',imu_off='/analysis-assets/publication-head-full-20261014-v1'),
        budget=dict(samples=2340,jobs=18,mdm_calls=2340000,branch_examples=9360000,encoder_calls=2340,caption_batches=414,
            caption_examples=25866,semantic_batches=81,training_updates=0,absolute_seconds=28800,per_job_seconds=3600,
            memory_bytes=8*1024**3,first_failure_stop=True,automatic_failure_retry=False),
        scientific_limits=['Development val used for model design, not formaltest. This is a candidate-specific condition check, not automatic adoption.',
            'All157 text-off and common103 four-condition populations are separate; unequal-population FID and retrieval are not compared.',
            'Text-off against original captions diagnoses loss of target semantics; the input caption is disabled, not replaced.',
            'IMU mismatch is an intentionally conflicting negative control; donor GT is diagnostic only and never a model input.',
            'Strict missing gates reuse3 frozen MDM samples per source without inventing training-seed replication.',
            'Compatible text edits, conditionalMultimodality32x10, modern backbone, official IMUPoser training and formaltest remain pending.',
            'Head joint, contact and floor are proxies; physical sensor-mount recovery remains uncertified.'])
    for sample in base['sampling_seeds']:
        for condition,seed in [('imu_off',None)]+[('paired',seed) for seed in base['training_seeds']]:
            ref=reference_artifact(base,condition,seed,sample);prior=read(verify(ref));expected.append(ref)
            assert len(prior['rows'])==157 and prior['arm']==('MDM' if condition=='imu_off' else 'frozen_copy')
            rows,metrics=reference_population(plan,prior['rows'],prior['embeddings'],plan['common_ids'])
            reused.append(dict(id=f'{condition}-{seed or 0}-{sample}',condition=condition,training_seed=seed,sampling_seed=sample,
                common_metrics=metrics,common_rows=rows,reused=True,reference=ref))
    for a in expected:verify(a)
    output.mkdir(parents=True);ANALYSIS.mkdir(parents=True)
    for entry in reused:write(ANALYSIS/'passes'/(entry['id']+'.json'),entry)
    prior=read(verify(reference_artifact(base,'imu_off',None,base['sampling_seeds'][0])))
    with np.load(verify(prior['embeddings'])) as z:
        np.savez_compressed(output/'evaluation_reference.npz',text=z['text'],GT=z['GT'],ids=z['ids'])
    plan['evaluation_reference']=artifact(output/'evaluation_reference.npz')
    write(output/'plan.json',plan)
    write(ANALYSIS/'live.json',dict(title='步骤12 · 冻结复制层候选的条件贡献',status='prepared',plan=artifact(output/'plan.json'),examples=plan['examples'],
        training_seeds=plan['training_seeds'],sampling_seeds=plan['sampling_seeds'],donors=mapping,excluded_mismatch=excluded,
        passes=[{k:p[k] for k in ('id','condition','training_seed','sampling_seed','common_metrics','reused')} for p in reused],
        summary=aggregate_conditions(reused),progress=None,completed_samples=0,total_samples=2340,notes=plan['scientific_limits'],
        reference_roots=plan['reference_roots'],candidate_automatically_adopted=False))
    print(dict(new_samples=2340,reused_passes=len(reused),common_sources=103,mismatch_unavailable=54),flush=True)


class Guard(FullGuard):
    def __init__(self,context,plan):
        super().__init__(context,dict(plan,budget=plan['budget']))
    def forward(self,module,args):
        self.state['mdm_calls']+=1
        if self.state['mdm_calls']>self.context['job']['samples']*1000:raise RuntimeError('Condition forward cap')


def worker(plan_path,context_path,output):
    plan,context=read(plan_path),read(context_path);guard=Guard(context,plan)
    try:
        if artifact(plan_path)!=context['plan'] or os.environ.get('CUDA_VISIBLE_DEVICES')!=context['gpu_uuid']:raise ValueError('Plan/GPU identity')
        for a in plan['expected_artifacts']:verify(a)
        job=context['job'];condition=job['condition'];examples=[r for r in plan['examples'] if r['motion_id'] in job['motion_ids']]
        dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ('motion_mean','motion_std')]
        data={}
        for r in plan['examples']:
            with np.load(verify(r['input'])) as z:data[r['motion_id']]={k:z[k].copy() for k in ('motion','gt','imu','reference','timestamps')}
            data[r['motion_id']].update(text=r['caption'],sensor_mask=np.array([False,False,False,False,True,False]))
        torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats();torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.manual_seed(job['training_seed']);np.random.seed(job['sampling_seed'])
        state=torch.load(verify(job['checkpoint']),map_location='cpu',weights_only=True)
        assert state['updates']==8000 and state['control_config']['reference_mode']=='none' and state['adapter_bias_frozen_zero']
        model,diffusion,controlled,encoder,original,handles,backbone=convert_loaded_model(load_model(SimpleNamespace(common=plan['common'],mean=mean,std=std),state,'cuda:0'),state)
        assert state['checkpoint_schema']=='publication-frozen-copy-imu-v1' and state['copied_layers_frozen']
        assert all(torch.equal(a,b) for a,b in zip(controlled.layers.parameters(),controlled.control_layers.parameters()))
        assert torch.count_nonzero(controlled.input_projection.bias).item()==0
        model.eval()
        for p in model.parameters():p.requires_grad_(False)
        assert all(a.bias is not None and not torch.count_nonzero(a.bias).item() for a in controlled.adapters)
        model.register_forward_pre_hook(guard.forward);encoder.register_forward_pre_hook(guard.encoder_forward);del state
        output.mkdir(parents=True,exist_ok=False);public=Path(plan['analysis_directory'])/'cases'/job['id'];public.mkdir(parents=True)
        cache={};ordered=sorted(dataset['records'],key=lambda r:r['motion_id']);guard.state['phase']='caption_cache';guard.publish()
        with torch.inference_mode():
            for start in range(0,len(ordered),64):
                chunk=ordered[start:start+64];embedding=model.encode_text([r['text'] for r in chunk]);guard.ensure_finite(embedding,'CLIP')
                guard.state['caption_batches']+=1;guard.state['caption_examples']+=len(chunk)
                for i,r in enumerate(chunk):
                    if r['motion_id'] in job['motion_ids']:cache[r['motion_id']]=embedding[:,i:i+1].clone()
        guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original);guided.eval()
        rows=[];features=[];guard.state['phase']='sampling';guard.publish()
        for r in examples:
            mid=r['motion_id'];item=data[mid];donor_id=plan['donors'].get(mid) if condition=='imu_mismatch' else None
            altered,flags=alter_inputs(item,condition,data[donor_id] if donor_id else None)
            _,y=batch_inputs([dict(altered,motion=np.zeros((r['frames'],263),np.float32))],[flags],'cuda:0')
            y['text_embed']=cache[mid] if flags['text_present'] else torch.zeros_like(cache[mid])
            with torch.inference_mode():y['imu_control'],y['imu_condition_present']=encode_control(encoder,y,mode='none')
            y.pop('imu_reference');y.update(imu_control_mode='none',text_scale=2.5,imu_scale=1.,joint_scale=1.,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
            generated,random=sample_addressed_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],
                sample_seed=job['sampling_seed'],backbone_id=plan['common']['backbone']['sha256'],run_guard=guard)
            decoded=backbone.decode_motion(generated);guard.ensure_finite(decoded,'decoded');motion=decoded[0].cpu().numpy();features.append(generated[0,:,0].T.cpu().numpy())
            metrics=evaluate_motion(motion,item['gt'],'head');metrics.update(evaluate_sensor_relative(motion,item['gt'],'head'))
            metrics={k:v for k,v in metrics.items() if isinstance(v,(float,int)) and not isinstance(v,bool)}
            contacts=np.rint((item['motion']*std+mean)[:,-4:]).astype(bool);metrics.update(quality_proxy(motion,contacts))
            if donor_id:
                donor_metrics=evaluate_sensor_relative(motion,data[donor_id]['gt'],'head')
                metrics.update({'donor_'+k:v for k,v in donor_metrics.items() if isinstance(v,(float,int)) and not isinstance(v,bool)})
            path=output/(mid+'.npz');np.savez_compressed(path,normalized_humanml263=generated.cpu().numpy(),motion=motion[None],frame_mask=np.ones((1,r['frames']),bool))
            row=dict(motion_id=mid,condition=condition,training_seed=job['training_seed'],sampling_seed=job['sampling_seed'],donor_id=donor_id,
                input=r['input'],checkpoint=job['checkpoint'],source=artifact(path),random_plans=random,metrics=metrics,
                conditioning=dict(text_present=flags['text_present'],imu_present=True,imu_head_sha256=array_sha(altered['imu'][:,4]),target_IMU_sha256=array_sha(item['imu'][:,4]),
                    donor_input=next(r['input'] for r in plan['examples'] if r['motion_id']==donor_id) if donor_id else None))
            rows.append(row);write(path.with_suffix('.json'),row);write(public/(mid+'.json'),dict(arm=condition,motion_id=mid,motion=motion.tolist(),metrics=metrics,provenance=row))
            guard.state['samples']+=1;guard.state['decodes']+=1;guard.state['active_case']=mid;guard.publish();print(job['id'],mid,guard.state['samples'],flush=True)
        guard.state['phase']='semantic_evaluation';guard.publish();evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'))
        means=[mean,std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
        text,embedding=co_embeddings(evaluator,vectorizer,examples,features,means,guard)
        with np.load(verify(plan['evaluation_reference'])) as z:
            allids=z['ids'].tolist();indices=[allids.index(r['motion_id']) for r in examples];gt=z['GT'][indices].copy();reference_text=z['text'][indices].copy()
        np.testing.assert_allclose(text,reference_text,atol=2e-5,rtol=2e-5)
        groups=plan['full_retrieval'] if condition=='text_off' else plan['common_retrieval']
        rows,metrics=population(rows,reference_text,embedding,gt,groups,20261217)
        common_indices=[i for i,r in enumerate(rows) if r['motion_id'] in plan['common_ids']]
        common_rows,common_metrics=population([rows[i] for i in common_indices],reference_text[common_indices],embedding[common_indices],gt[common_indices],plan['common_retrieval'],20261217)
        np.savez_compressed(output/'embeddings.npz',text=reference_text,generated=embedding,GT=gt,ids=np.array([r['motion_id'] for r in examples]))
        for row in rows:
            mid=row['motion_id'];write(output/(mid+'.json'),row);page=read(public/(mid+'.json'));page.update(metrics=row['metrics'],provenance=row);write(public/(mid+'.json'),page)
        n=len(examples);assert guard.state['samples']==guard.state['decodes']==guard.state['encoder_calls']==n and guard.state['mdm_calls']==n*1000
        assert guard.state['caption_batches']==23 and guard.state['caption_examples']==1437 and guard.state['semantic_batches']==(n+31)//32
        result=dict(**job,rows=rows,metrics=metrics,common_rows=common_rows,common_metrics=common_metrics,reused=False,
            embeddings=artifact(output/'embeddings.npz'),case_directory=str(public.relative_to(Path(plan['analysis_directory']))))
        write(output/'pass.json',result);write(Path(plan['analysis_directory'])/'passes'/(job['id']+'.json'),result)
        guard.state.update(status='completed',phase='completed');guard.publish()
    except BaseException as error:
        guard.state.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)));guard.publish();raise


def finish(plan_path,run):
    plan=read(plan_path);root=Path(plan['analysis_directory']);counts={k:0 for k in ('samples','mdm_calls','encoder_calls','caption_batches','caption_examples','semantic_batches')}
    dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ('motion_mean','motion_std')]
    noise_groups={};metric_replays=0
    for job in plan['jobs']:
        state=read(run/job['id']/'worker_status.json');assert state['status']=='completed'
        for key in counts:counts[key]+=state[key]
        result=read(run/job['id']/'artifacts/pass.json');assert [r['motion_id'] for r in result['rows']]==job['motion_ids']
        prior=read(verify(reference_artifact(read(verify(plan['base_plan'])),'paired',job['training_seed'],job['sampling_seed'])));index={r['motion_id']:r for r in prior['rows']}
        for row in result['rows']:
            assert row['random_plans'][0]['random_plan_id']==index[row['motion_id']]['random_plans'][0]['random_plan_id']
            noise_groups[(job['sampling_seed'],row['motion_id'])]=row['random_plans'][0]['random_plan_id']
            with np.load(verify(row['source'])) as z:motion=z['motion'][0];assert np.isfinite(z['normalized_humanml263']).all() and z['frame_mask'].all()
            with np.load(verify(row['input'])) as z:gt=z['gt'];raw=z['motion'].copy()
            replay=evaluate_motion(motion,gt,'head');replay.update(evaluate_sensor_relative(motion,gt,'head'))
            replay.update(quality_proxy(motion,np.rint((raw*std+mean)[:,-4:]).astype(bool)))
            for key,value in replay.items():
                if key in row['metrics'] and isinstance(value,(float,int)):assert np.isclose(value,row['metrics'][key],rtol=1e-10,atol=1e-10);metric_replays+=1
        with np.load(verify(result['embeddings'])) as z:
            _,metrics=population(result['rows'],z['text'],z['generated'],z['GT'],plan['full_retrieval'] if job['condition']=='text_off' else plan['common_retrieval'],20261217)
            assert metrics==result['metrics']
    for key,value in counts.items():assert value==plan['budget'][key],(key,value,plan['budget'][key])
    write(root/'audit.json',dict(status='passed',counts=counts,common_sources=103,full_sources=157,mismatch_unavailable=54,
        paired_noise_groups=len(noise_groups),control_scalar_replays=metric_replays,training_updates=0,source_stretching=False))
    live=read(root/'live.json');live.update(status='completed',completed_samples=2340,audit='audit.json');write(root/'live.json',live)
    write(root/'summary.json',dict(status='completed',common103_summary=live['summary'],full157_text_off=[p for p in live['passes'] if p['condition']=='text_off'],notes=plan['scientific_limits']))


def execute(plan_path,run):
    if run.exists():raise FileExistsError(run)
    plan=read(plan_path)
    for a in plan['expected_artifacts']:verify(a)
    run.mkdir(parents=True);start=time.monotonic();deadline=start+plan['budget']['absolute_seconds'];completed=[];done=0;uuid=plan['preferred_gpu_uuid']
    def status(name,**extra):write(run/'queue_status.json',dict(status=name,plan=artifact(plan_path),completed_jobs=completed,completed_samples=done,elapsed_seconds=time.monotonic()-start,budget=plan['budget'],**extra))
    status('running');live=read(Path(plan['analysis_directory'])/'live.json');live['status']='running';write(Path(plan['analysis_directory'])/'live.json',live)
    try:
        if not read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']:raise ValueError('Standing GPU authorization')
        with (Path('/tmp')/('itm-b0-'+uuid+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for job in plan['jobs']:
                directory=run/job['id'];directory.mkdir();context=dict(plan=artifact(plan_path),job=job,gpu_uuid=uuid,previous_samples=done,
                    status_path=str(directory/'worker_status.json'),deadline_monotonic=min(deadline,time.monotonic()+plan['budget']['per_job_seconds']))
                write(directory/'execution.json',context)
                def check():
                    if time.monotonic()>=context['deadline_monotonic']:raise TimeoutError('Condition parent deadline')
                preflight_gpu(uuid,evidence_dir=directory/'preflight',check=check)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
                command=[sys.executable,str(Path(__file__).resolve()),'worker','--plan',str(plan_path),'--context',str(directory/'execution.json'),'--output',str(directory/'artifacts')]
                with (directory/'worker.log').open('x') as log:
                    child=subprocess.Popen(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT);write(directory/'process.json',dict(pid=child.pid,command=command))
                    try:code=child.wait(timeout=max(.01,context['deadline_monotonic']-time.monotonic()))
                    except BaseException:child.kill();child.wait();raise
                state=read(directory/'worker_status.json')
                if code or state['status']!='completed':raise RuntimeError(f'Condition worker failed {job["id"]}: {code}')
                result=read(directory/'artifacts/pass.json');live=read(Path(plan['analysis_directory'])/'live.json')
                live['passes'].append({k:result[k] for k in ('id','condition','training_seed','sampling_seed','common_metrics','metrics','reused')});live['summary']=aggregate_conditions(live['passes']);write(Path(plan['analysis_directory'])/'live.json',live)
                completed.append(dict(job=job['id'],status=artifact(directory/'worker_status.json')));done+=job['samples'];status('running')
            finish(plan_path,run);status('completed')
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error));status('failed',failure=failure)
        path=Path(plan['analysis_directory'])/'live.json';live=read(path);live.update(status='failed',failure=failure);write(path,live);raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('prepare');q.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('execute');q.add_argument('--plan',type=Path,required=True);q.add_argument('--run',type=Path,required=True)
    q=sub.add_parser('worker')
    for key in ('plan','context','output'):q.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.output.resolve())
    elif a.action=='execute':execute(a.plan.resolve(),a.run.resolve())
    else:worker(a.plan.resolve(),a.context.resolve(),a.output.resolve())
