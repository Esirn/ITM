#!/usr/bin/env python3
"""Single-factor frozen-copy experiment; original comparator artifacts remain read-only.

Each training seed is one bounded worker. Historical checkpoints/data are read-only.
Full population sampling is a separate experiment; previews never select weights.
"""
import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from itm.models.mdm_correction import artifact, read, verify, array_sha, encode_control
from itm.models.mdm_imu_control import MDMIMUControlConfig, make_imu_control_encoder, configure_control_training, make_text_imu_guidance_model
from itm.models.mdm_controlnet_baseline import convert_loaded_model
from itm.models.mdm_frozen_copy import configure_frozen_copy_training
from itm.models.mdm_sampling import sample_addressed_ddpm
from itm.metrics.canonical_b0 import evaluate_motion
from itm.metrics.sensor_relative import evaluate_sensor_relative
from itm.metrics.humanml_semantics import evaluator_features, padded_motion, restore_embedding_order, text_tokens
from itm.data.caption_time import parse_timed_caption
from itm_contended_gpu_preflight import preflight_gpu
from run_expanded_canonical_training import ROOT, write
from run_mdm_correction_worker import load_model, batch_inputs
from analyze_head_condition_contribution import quality_proxy
from evaluate_head_semantics import load_evaluator

SEEDS=(20261012,20261013,20261014)
ARMS={'frozen_copy':'none'}
PREVIEWS=('001539','002137','014437','012696')
DATA=ROOT/'outputs/itm_rework/data/publication_inputs_20261014_v1/dataset.json'
OLD_PLAN=ROOT/'docs/itm_rework/protocol/publication_head_reference_ablation_20261014_v1/plan.json'
OLD_RUN=ROOT/'outputs/itm_rework/method/publication_head_reference_ablation_authorized_20261014_v1'
OLD_PUBLIC=ROOT/'outputs/itm_rework/analysis/publication-head-reference-20261014-v1'


def same_zero_bias_training(model):
    parameters=configure_frozen_copy_training(model)
    for connector in [model.seqTransEncoder.input_projection,*model.seqTransEncoder.adapters]:
        if connector.bias.requires_grad or torch.count_nonzero(connector.bias).item():
            raise ValueError('All zero-connector biases must remain frozen at zero')
    return parameters


def load_controlnet_model(package,state,device):
    return convert_loaded_model(load_model(package,state,device),state)


def reference_point(plan,seed,update):
    # Probe diagnostics have no equal-budget absolute checkpoint at update64.
    old_update=update if plan['stage']=='formal' else 0
    point=read(OLD_RUN/str(seed)/'artifacts'/f'point-{old_update:04d}.json')
    public=Path(plan['analysis_directory'])
    methods={}
    for arm,method in point['methods'].items():
        if arm not in ('absolute','MDM'):continue
        directory=Path('references')/str(seed)/arm/f'{old_update:04d}'
        for row in method['rows']:
            destination=public/directory/(row['motion_id']+'.json')
            if not destination.exists():write(destination,read(OLD_PUBLIC/method['case_directory']/(row['motion_id']+'.json')))
        methods[arm]=dict(method,case_directory=str(directory),reused=True,original_update=old_update)
    if plan['stage']=='formal':
        cn_run=ROOT/'outputs/itm_rework/method/publication_controlnet_formal_authorized_20261015_v1'
        cn_public=ROOT/'outputs/itm_rework/analysis/publication-controlnet-formal-20261015-v1'
        cn=read(cn_run/str(seed)/'artifacts'/f'point-{update:04d}.json')
        point['validation']['controlnet']=cn['validation']['controlnet']
        if update:
            method=cn['methods']['controlnet'];directory=Path('references')/str(seed)/'controlnet'/f'{update:04d}'
            for row in method['rows']:
                destination=public/directory/(row['motion_id']+'.json')
                if not destination.exists():write(destination,read(cn_public/method['case_directory']/(row['motion_id']+'.json')))
            methods['controlnet']=dict(method,case_directory=str(directory),reused=True,original_update=update)
    return point,methods


def prepare(output,stage):
    if output.exists():raise FileExistsError(output)
    old=read(OLD_PLAN);dataset=read(verify(old['dataset']))
    analysis=ROOT/f'outputs/itm_rework/analysis/publication-frozen-copy-{stage}-20261016-v1'
    if analysis.exists():raise FileExistsError(analysis)
    updates=64 if stage=='probe' else 8000
    checkpoints=[0,64] if stage=='probe' else list(range(0,8001,800))
    seeds=old['seeds'][:1] if stage=='probe' else old['seeds']
    config=dict(old['control_config'],reference_mode='none')
    for s in seeds:
        verify(s['initial']);verify(s['schedule'])
    dependencies=[Path(__file__),ROOT/'src/itm/models/mdm_controlnet_baseline.py',
        ROOT/'tests/test_mdm_frozen_copy.py',ROOT/'src/itm/models/mdm_frozen_copy.py',ROOT/'scripts/analyze_publication_frozen_copy_v2.py',
        ROOT/'scripts/check_publication_frozen_copy_frontend.cjs',ROOT/'src/itm/demo/static/frozen-copy-review.html',
        ROOT/'src/itm/demo/static/frozen-copy-review.js']
    expected=old['expected_artifacts']+[artifact(p) for p in dependencies]+[artifact(ROOT/'docs/itm_rework/protocol/publication_controlnet_formal_20261015_v1/plan.json')]
    for a in expected+old['input_artifacts']:verify(a)
    if stage=='formal':
        probe=ROOT/'outputs/itm_rework/protocol/publication_frozen_copy_probe_delivery_20261016_v2/audit.json'
        if read(probe)['status']!='passed':raise ValueError('Passing bounded probe delivery required')
        observer=ROOT/'outputs/itm_rework/analysis/publication-frozen-copy-probe-20261016-v1/completion_observer_v2.json'
        if read(observer)['status']!='completed':raise ValueError('Passing probe browser delivery required')
    output.mkdir(parents=True);analysis.mkdir(parents=True)
    count=len(checkpoints)
    plan=dict(version='publication-frozen-copy-imu-v1',stage=stage,comparison_training_plan=artifact(OLD_PLAN),
        dataset=old['dataset'],common=old['common'],control_config=config,seeds=seeds,
        full_controlnet_training_plan=artifact(ROOT/'docs/itm_rework/protocol/publication_controlnet_formal_20261015_v1/plan.json'),
        one_factor='Copied8-layer parameter trainability only; retain dropout and all numerical contracts',delivery_revision='v2_model_code_unchanged',
        parameter_counts=dict(frozen_copy=8967168,controlnet=25789440,absolute=8705024),
        updates_per_arm=updates,epochs_per_arm=updates*16/1280,batch_size=16,
        checkpoint_updates=checkpoints,checkpoint_interval=64 if stage=='probe' else 800,
        optimizer=old['optimizer'],gradient_clip_norm=old['gradient_clip_norm'],objective=old['objective'],
        architecture=dict(task_adaptation=True,paper='https://arxiv.org/abs/2302.05543',
            frozen='Original MDM, CLIP, text/time/input/output projections AND all8 copied Transformer layers',
            trainable='Same absolute IMU encoder, zero input projection and8 zero output projections;8,967,168 parameters',
            branch_input='Noisy-motion/time/text tokens plus zero-projected IMU; no GT trajectory or clean motion at inference',
            zero_connector_bias='Frozen zero on input and all8 output connectors',
            branch_dropout='Copied pretrained0.1 dropout retained in train mode despite frozen weights; same exposure seed as full ControlNet',
            missing='Strict per-example and per-frame residual gates; prepended text/time token is not directly modified'),
        validation=old['validation'],validation_scope=old['validation_scope'],previews=old['previews'],
        preview_sampling_seed=old['preview_sampling_seed'],semantic_assets=old['semantic_assets'],mdm_root=old['mdm_root'],
        precision=old['precision'],snapshot_selection='Fresh final-budget weights; no checkpoint or design selection from probe/previews.',
        counts_per_pair=dict(training_exposures=updates*16,validation_examples=count*1140,
            encoder_calls=updates*16+count*1140+(count-1)*4,mdm_training_calls=updates*16,mdm_validation_calls=count*1140,
            mdm_preview_calls=(count-1)*4000,caption_batches=23,caption_examples=1437,preview_samples=(count-1)*4,
            semantic_batches=count),
        queue_budget=dict(seed_pairs=len(seeds),absolute_seconds=900 if stage=='probe' else 21600,
            per_pair_seconds=900 if stage=='probe' else 7200,memory_bytes=8*1024**3,
            training_updates=updates*len(seeds),training_exposures=updates*16*len(seeds),
            validation_examples=count*1140*len(seeds),preview_samples=(count-1)*4*len(seeds),
            first_failure_stop=True,automatic_failure_retry=False),
        preferred_gpu_uuid=old['preferred_gpu_uuid'],analysis_directory=str(analysis),
        input_artifacts=old['input_artifacts'],expected_artifacts=expected,
        scientific_limits=['New frozen-copy absolute candidate; not automatically adopted and not an official motion ControlNet implementation.',
            'Only copied-layer parameter trainability changes versus full ControlNet. Dropout, architecture, inputs, RNG and updates stay fixed; compute is measured, not inferred from trainable parameters.',
            'Development val only, not formaltest; four-source single-repeat previews do not support FID/R-precision/MM.',
            'Probe64 updates are implementation validation only; formal training restarts from the original initialization.',
            'Joint/contact/floor proxies do not certify physical sensor closure; human semantic review remains pending.'])
    if stage=='formal':
        plan['implementation_probe']=artifact(probe)
        pipeline_files=['scripts/run_frozen_copy_pipeline.py','scripts/run_publication_frozen_copy_full.py',
            'scripts/observe_publication_frozen_copy_full.py','scripts/publication_frozen_copy_full_metrics.py',
            'scripts/check_publication_frozen_copy_full_frontend.cjs','src/itm/demo/static/frozen-copy-full-review.html',
            'src/itm/demo/static/frozen-copy-full-review.js']
        plan['expected_artifacts'] += [artifact(ROOT/p) for p in pipeline_files]
    write(output/'plan.json',plan)
    for name in ('native_text_scope.json','native_text_dataset_scope.json'):
        write(analysis/name,read(OLD_PUBLIC/name))
    write(analysis/'live.json',dict(title='步骤11 · 冻结复制层结构验证'+(' · 64更新实现核验' if stage=='probe' else ' · 三种子同预算训练'),
        status='prepared',stage=stage,plan=artifact(output/'plan.json'),seeds=[s['seed'] for s in seeds],points=[],progress=None,
        previews=plan['previews'],notes=plan['scientific_limits']))
    print(dict(stage=stage,seeds=len(seeds),updates=updates,plan=str(output/'plan.json')),flush=True)


class PairGuard:
    def __init__(self,context,plan):
        self.context,self.plan=context,plan
        self.started=self.last_phase_time=time.monotonic();self.last_phase='loading'
        self.phase_seconds={}
        self.state=dict(status='running',seed=context['seed'],phase='loading',updates={a:0 for a in ARMS},training_exposures=0,
            validation_examples=0,mdm_training_calls=0,mdm_validation_calls=0,mdm_preview_calls=0,encoder_calls=0,
            caption_batches=0,caption_examples=0,preview_samples=0,decodes=0,semantic_batches=0,peak_allocated_bytes=0)
        self.persist()
    def check(self):
        if time.monotonic()>=self.context['deadline_monotonic']:raise TimeoutError('Paired training deadline')
        if torch.cuda.is_initialized():
            peak=torch.cuda.max_memory_allocated();self.state['peak_allocated_bytes']=max(peak,self.state['peak_allocated_bytes'])
            if peak>self.plan['queue_budget']['memory_bytes']:raise MemoryError('Paired training memory cap')
    def bump(self,key,amount=1):
        self.check();self.state[key]+=amount
        limits=self.plan['counts_per_pair']
        if key in limits and self.state[key]>limits[key]+(4000 if key=='mdm_preview_calls' and self.context['baseline_required'] else 0):raise RuntimeError('Count limit '+key)
    def forward(self,module,args):self.bump('mdm_'+('preview' if self.state['phase']=='preview' else self.state['phase'])+'_calls')
    def before_denoise(self,case,step,examples):self.check();self.state['active_case']=case;self.state['active_step']=step
    def ensure_finite(self,value,stage):
        if isinstance(value,dict):
            for v in value.values():self.ensure_finite(v,stage)
        elif torch.is_tensor(value) and not torch.isfinite(value).all():raise FloatingPointError(stage)
    def persist(self):
        now=time.monotonic();self.phase_seconds[self.last_phase]=self.phase_seconds.get(self.last_phase,0.)+now-self.last_phase_time
        self.last_phase_time=now;self.last_phase=self.state['phase']
        self.state.update(elapsed_seconds=now-self.started,phase_seconds=self.phase_seconds)
        write(self.context['status_path'],self.state)
    def publish(self):
        self.persist();path=Path(self.plan['analysis_directory'])/'live.json';live=read(path)
        live['progress']=dict(self.state);live['status']='running';write(path,live)


def checkpoint(model,encoder,controlled,optimizer,plan,plan_path,seed,arm,update,output,frozen,guard):
    for name,p in model.named_parameters():
        if name in frozen and array_sha(p)!=frozen[name]:raise ValueError('Frozen parameter changed: '+name)
    for adapter in controlled.adapters:
        if adapter.bias.requires_grad or torch.count_nonzero(adapter.bias).item():raise ValueError('Bias changed')
    path=output/arm/f'checkpoint-{update:04d}.pt';path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    payload=dict(checkpoint_schema='publication-frozen-copy-imu-v1',control_config=dict(plan['control_config'],reference_mode=ARMS[arm]),
        imu_encoder=encoder.state_dict(),adapters=controlled.adapters.state_dict(),seed=seed,arm=arm,updates=update,
        control_layers=controlled.control_layers.state_dict(),input_projection=controlled.input_projection.state_dict(),
        head_exposures=update*16,plan=artifact(plan_path),dataset=plan['dataset'],imu_normalization=read(verify(plan['dataset']))['normalization'],
        frozen_parameters_verified=True,copied_layers_frozen=True,branch_train_dropout_unchanged=True,adapter_bias_frozen_zero=True,semantic_admission=False)
    if update==plan['updates_per_arm']:payload['optimizer']=optimizer.state_dict()
    torch.save(payload,path.with_suffix('.pt.tmp'));guard.check();os.replace(path.with_suffix('.pt.tmp'),path)
    return artifact(path)


def worker(plan_path,context_path,output):
    plan,context=read(plan_path),read(context_path);guard=PairGuard(context,plan);models={};logs={}
    try:
        if artifact(plan_path)!=context['plan'] or os.environ.get('CUDA_VISIBLE_DEVICES')!=context['gpu_uuid']:raise ValueError('Plan/GPU identity mismatch')
        for a in plan['expected_artifacts']+plan['input_artifacts']:verify(a)
        torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
        torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        seed=context['seed'];seed_plan=next(s for s in plan['seeds'] if s['seed']==seed)
        torch.manual_seed(seed);np.random.seed(seed)
        dataset=read(verify(plan['dataset']));data={};records={r['motion_id']:r for r in dataset['records']}
        for r in dataset['records']:
            with np.load(verify(r['input'])) as z:data[r['motion_id']]={k:z[k].copy() for k in ('motion','gt','imu','reference','timestamps','acceleration','orientation')}
            data[r['motion_id']].update(text=r['text'],sensor_mask=np.array([False,False,False,False,True,False]))
        mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ('motion_mean','motion_std')]
        initial=torch.load(verify(seed_plan['initial']),map_location='cpu',weights_only=True)
        output.mkdir(parents=True,exist_ok=False)
        for arm,mode in ARMS.items():
            state=dict(initial,control_config=dict(plan['control_config'],reference_mode=mode))
            values=load_controlnet_model(SimpleNamespace(common=plan['common'],mean=mean,std=std),state,'cuda:0')
            model,diffusion,controlled,encoder,original,handles,backbone=values
            parameters=same_zero_bias_training(model)
            frozen={n:array_sha(p) for n,p in model.named_parameters() if not p.requires_grad}
            optimizer=torch.optim.AdamW(parameters,**dict(plan['optimizer'],betas=tuple(plan['optimizer']['betas'])))
            model.register_forward_pre_hook(guard.forward)
            encoder.register_forward_pre_hook(lambda module,args:guard.bump('encoder_calls'))
            models[arm]=dict(model=model,diffusion=diffusion,controlled=controlled,encoder=encoder,original=original,handles=handles,
                backbone=backbone,optimizer=optimizer,parameters=parameters,frozen=frozen)
            logs[arm]=(output/(arm+'-updates.jsonl')).open('x')
        copied=models['frozen_copy']['controlled']
        assert len(copied.layers)==len(copied.control_layers)==8
        assert all(torch.equal(a,b) and a.data_ptr()!=b.data_ptr() for a,b in zip(copied.layers.parameters(),copied.control_layers.parameters()))
        write(output/'initialization_check.json',dict(seed=seed,copied_pretrained_layers_identical=True,frozen_bias=True,
            frozen_parameter_hashes=models['frozen_copy']['frozen'],trainable_parameters={a:sum(p.numel() for p in m['parameters']) for a,m in models.items()},
            main_ITM_trainable_parameters=8705024,full_controlnet_trainable_parameters=25789440,branch_parameters=sum(p.numel() for p in copied.control_layers.parameters()),
            copied_layer_trainable_parameters=sum(p.numel() for p in copied.control_layers.parameters() if p.requires_grad),
            copied_layer_train_mode=copied.control_layers.training))
        assert sum(p.numel() for p in models['frozen_copy']['parameters'])==8967168
        assert not any(p.requires_grad for p in copied.control_layers.parameters()) and copied.control_layers.training
        texts={};model=models['frozen_copy']['model'];model.eval()
        with torch.no_grad():
            ordered=sorted(data)
            for offset in range(0,len(ordered),64):
                ids=ordered[offset:offset+64];embedding=model.encode_text([data[mid]['text'] for mid in ids]).detach()
                if not torch.isfinite(embedding).all():raise FloatingPointError('CLIP cache')
                guard.bump('caption_batches');guard.bump('caption_examples',len(ids))
                for i,mid in enumerate(ids):texts[mid]=embedding[:,i:i+1].clone()
        evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'))
        previews=plan['previews'];caption_lengths=np.array([r['caption_length'] for r in previews]);lengths=np.array([r['frames'] for r in previews])
        words=np.stack([np.stack([vectorizer[t][0] for t in r['tokens']]).astype(np.float32) for r in previews])
        positions=np.stack([np.stack([vectorizer[t][1] for t in r['tokens']]).astype(np.float32) for r in previews])
        caption_order=np.argsort(caption_lengths)[::-1].copy();motion_order=np.argsort(lengths[caption_order])[::-1].copy()
        eval_mean,eval_std=[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
        def embeddings(features):
            values=np.stack([padded_motion(evaluator_features(f,mean,std,eval_mean,eval_std),r['frames']) for f,r in zip(features,previews)])
            with torch.inference_mode():
                text,motion=evaluator.get_co_embeddings(torch.from_numpy(words[caption_order]),torch.from_numpy(positions[caption_order]),
                    torch.from_numpy(caption_lengths[caption_order]),torch.from_numpy(values[caption_order]),torch.from_numpy(lengths[caption_order]))
            guard.bump('semantic_batches')
            return [restore_embedding_order(v.numpy(),caption_order,motion_order) for v in (text,motion)]
        gt_text,gt_embed=embeddings([data[r['motion_id']]['motion'] for r in previews])
        validation=read(verify(plan['validation']))
        schedule=[json.loads(line) for line in verify(seed_plan['schedule']).read_text().splitlines()]
        def validate(arm,update):
            m=models[arm];m['model'].eval();guard.state['phase']='validation';guard.state['active_arm']=arm;guard.publish();rows=[]
            with torch.no_grad():
                for row in validation:
                    item=data[row['motion_id']];x0,y=batch_inputs([item],[row],'cuda:0');y['text_embed']=texts[row['motion_id']]
                    y['imu_control'],y['imu_condition_present']=encode_control(m['encoder'],y,mode=ARMS[arm]);y['imu_control_mode']=ARMS[arm]
                    noise=np.random.RandomState(row['noise_seed']).standard_normal(tuple(x0.shape)).astype(np.float32)
                    t=torch.tensor([row['timestep']],device='cuda:0');xt=m['diffusion'].q_sample(x0,t,noise=torch.from_numpy(noise).to('cuda:0'))
                    pred=m['model'](xt,m['diffusion']._scale_timesteps(t),y=y)
                    guard.ensure_finite(pred,'validation');loss=float((pred-x0).double().square().mean())
                    rows.append(dict(**row,mse=loss,frames=records[row['motion_id']]['frames'],noise_sha256=array_sha(noise)))
                    guard.bump('validation_examples')
            path=output/arm/f'validation-{update:04d}.json';write(path,rows)
            return dict(rows=artifact(path),**{split:float(np.mean([r['mse'] for r in rows if r['split']==split])) for split in ('train','val')})
        def generate(arm,update,checkpoint_identity,baseline=False):
            m=models[arm];m['model'].eval();guard.state['phase']='preview';guard.state['active_arm']='MDM' if baseline else arm;guard.publish()
            guided=make_text_imu_guidance_model(m['model'],mode='factorized',branch_execution='batched',bypass_encoder=m['original']);guided.eval()
            features=[];payloads=[];sources=[]
            for r in previews:
                mid=r['motion_id'];item=data[mid];row=dict(text_present=True,imu_present=not baseline)
                inference_item=dict(item,motion=np.zeros_like(item['motion']))
                _,y=batch_inputs([inference_item],[row],'cuda:0');y['text_embed']=texts[mid]
                if baseline:y['imu_control']=torch.zeros((1,r['frames'],512),device='cuda:0')
                else:
                    with torch.no_grad():y['imu_control'],y['imu_condition_present']=encode_control(m['encoder'],y,mode=ARMS[arm])
                y['imu_control_mode']=ARMS[arm];y.pop('imu_reference');y.update(text_scale=2.5,imu_scale=1.,joint_scale=1.,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
                generated,random=sample_addressed_ddpm(guided,m['diffusion'],y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],
                    sample_seed=plan['preview_sampling_seed'],backbone_id=plan['common']['backbone']['sha256'],run_guard=guard)
                joints=m['backbone'].decode_motion(generated);guard.ensure_finite(joints,'decoded preview')
                motion=joints[0].cpu().numpy();feature=generated[0,:,0].T.cpu().numpy();features.append(feature)
                raw=item['motion']*std+mean;contact=np.rint(raw[:,-4:]).astype(bool)
                assert np.allclose(raw[:,-4:],contact,atol=2e-5)
                metrics=evaluate_motion(motion,item['gt'],'head');metrics.update(evaluate_sensor_relative(motion,item['gt'],'head'))
                metrics={k:v for k,v in metrics.items() if isinstance(v,(int,float)) and not isinstance(v,bool)}
                metrics.update(quality_proxy(motion,contact))
                path=output/('MDM' if baseline else arm)/f'preview-{update:04d}'/(mid+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path,normalized_humanml263=generated.cpu().numpy(),motion=motion[None],gt=item['gt'][None],frame_mask=np.ones((1,len(motion)),bool))
                metadata=dict(arm='MDM' if baseline else arm,seed=seed,update=update,motion_id=mid,checkpoint=checkpoint_identity,input=r['input'],random_plans=random,
                    source=artifact(path),metrics=metrics,sample_seed=plan['preview_sampling_seed'])
                write(path.with_suffix('.json'),metadata);sources.append(metadata)
                payloads.append(dict(**{k:r[k] for k in ('motion_id','caption','source_group_id','frames')},fps=20,
                    timestamps=item['timestamps'].tolist(),head_acceleration=item['acceleration'][:,4].tolist(),
                    arm=metadata['arm'],seed=seed,update=update,motion=motion.tolist(),gt=item['gt'].tolist(),metrics=metrics,provenance=metadata))
                guard.state['preview_samples']+=1;guard.state['decodes']+=1;guard.check()
            text,embedding=embeddings(features);np.testing.assert_allclose(text,gt_text,atol=2e-5,rtol=2e-5)
            matching=np.linalg.norm(gt_text.astype(np.float64)-embedding.astype(np.float64),axis=-1)
            for payload,score in zip(payloads,matching):
                payload['metrics']['matching_score']=float(score)
                directory=Path(plan['analysis_directory'])/str(seed)/('MDM' if baseline else arm)/f'{update:04d}'
                directory.mkdir(parents=True,exist_ok=True);write(directory/(payload['motion_id']+'.json'),payload)
            rows=[dict(motion_id=p['motion_id'],metrics=p['metrics'],source=p['provenance']['source']) for p in payloads]
            keys=rows[0]['metrics'];means={k:float(np.mean([r['metrics'][k] for r in rows if r['metrics'][k] is not None])) if any(r['metrics'][k] is not None for r in rows) else None for k in keys}
            return dict(rows=rows,means=means,valid_n=4,checkpoint=checkpoint_identity,case_directory=str(directory.relative_to(Path(plan['analysis_directory']))))
        baseline=None
        for update in plan['checkpoint_updates']:
            if update:
                for m in models.values():same_zero_bias_training(m['model'])
                guard.state['phase']='training';guard.publish()
                for offset in range((update-plan['checkpoint_interval'])*16,update*16,16):
                    group=schedule[offset:offset+16]
                    for arm,m in models.items():
                        guard.state['active_arm']=arm;m['optimizer'].zero_grad(set_to_none=True);losses=[];noise_hashes=[]
                        for row in group:
                            item=data[row['motion_id']];x0,y=batch_inputs([item],[row],'cuda:0')
                            y['text_embed']=torch.where(y['text_condition_present'][None,:,None],texts[row['motion_id']],0)
                            y['imu_control'],y['imu_condition_present']=encode_control(m['encoder'],y,mode=ARMS[arm],seed=row['encoder_seed']);y['imu_control_mode']=ARMS[arm]
                            noise=np.random.RandomState(row['noise_seed']).standard_normal(tuple(x0.shape)).astype(np.float32);noise_hashes.append(array_sha(noise))
                            t=torch.tensor([row['timestep']],device='cuda:0');xt=m['diffusion'].q_sample(x0,t,noise=torch.from_numpy(noise).to('cuda:0'))
                            with torch.random.fork_rng(devices=[0]):
                                torch.manual_seed(row['encoder_seed'] ^ 0x434e4554)
                                prediction=m['model'](xt,m['diffusion']._scale_timesteps(t),y=y)
                            loss=(prediction-x0).square().mean()
                            if prediction.dtype!=torch.float32 or not torch.isfinite(loss):raise FloatingPointError('Training loss')
                            if loss.requires_grad:(loss/16).backward()
                            losses.append(float(loss.detach()));guard.bump('training_exposures')
                        norm=torch.nn.utils.clip_grad_norm_(m['parameters'],1.)
                        if not torch.isfinite(norm):raise FloatingPointError('Gradient')
                        m['optimizer'].step();guard.state['updates'][arm]+=1
                        logs[arm].write(json.dumps(dict(update=guard.state['updates'][arm],epoch=group[0]['epoch'],first_exposure=group[0]['exposure'],
                            last_exposure=group[-1]['exposure'],loss=float(np.mean(losses)),clip_norm=float(norm),per_sequence_mse=losses,noise_sha256=noise_hashes))+'\n')
                    if guard.state['updates']['frozen_copy']%50==0:
                        for stream in logs.values():stream.flush()
                        guard.publish();print('seed',seed,'paired updates',guard.state['updates'],'phase training',flush=True)
            point=dict(seed=seed,update=update,head_exposures_per_arm=update*16,validation={},methods={},checkpoints={})
            for arm,m in models.items():
                point['checkpoints'][arm]=checkpoint(m['model'],m['encoder'],m['controlled'],m['optimizer'],plan,plan_path,seed,arm,update,output,m['frozen'],guard)
                point['validation'][arm]=validate(arm,update)
            previous,reference=reference_point(plan,seed,update)
            if update==0:
                for split in ('train','val'):
                    assert point['validation']['frozen_copy'][split]==previous['validation']['absolute'][split], 'Nonzero initial effect'
            else:
                point['methods']['frozen_copy']=generate('frozen_copy',update,point['checkpoints']['frozen_copy'])
            point['methods'].update(reference)
            if plan['stage']=='formal':
                for reference_arm in ('absolute','controlnet'):point['validation'][reference_arm]=previous['validation'][reference_arm]
            point_path=output/f'point-{update:04d}.json';write(point_path,point)
            directory=Path(plan['analysis_directory']);public_path=directory/str(seed)/f'point-{update:04d}.json';write(public_path,point)
            live=read(directory/'live.json');live['points'].append(dict(seed=seed,update=update,path=str(public_path.relative_to(directory)),
                validation=point['validation'],methods={a:dict(means=v['means'],valid_n=v['valid_n'],case_directory=v['case_directory']) for a,v in point['methods'].items()},
                checkpoints=point['checkpoints']));write(directory/'live.json',live)
            guard.publish();print('published seed',seed,'update',update,'validation',point['validation'],flush=True)
        for stream in logs.values():stream.flush()
        expected=plan['counts_per_pair']
        for key in expected:
            if guard.state[key]!=expected[key]:raise ValueError('Incomplete '+key)
        if guard.state['mdm_preview_calls']!=plan['counts_per_pair']['mdm_preview_calls']:raise ValueError('Incomplete sampling forwards')
        if guard.state['preview_samples']!=plan['counts_per_pair']['preview_samples']:raise ValueError('Incomplete previews')
        if guard.state['updates']!={a:plan['updates_per_arm'] for a in ARMS}:raise ValueError('Incomplete paired updates')
        guard.state.update(status='completed',phase='completed',frozen_parameters_verified=True,adapter_bias_frozen_zero=True);guard.publish()
    except BaseException as error:
        guard.state.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)));guard.persist()
        live=read(Path(plan['analysis_directory'])/'live.json');live.update(status='failed',progress=guard.state);write(Path(plan['analysis_directory'])/'live.json',live)
        raise
    finally:
        for stream in logs.values():stream.close()
        for m in models.values():m['handles'].remove()


def execute(plan_path,run):
    if run.exists():raise FileExistsError(run)
    plan=read(plan_path)
    for a in plan['expected_artifacts']+plan['input_artifacts']:verify(a)
    if not read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']:raise ValueError('Standing GPU authorization required')
    run.mkdir(parents=True);start=time.monotonic();deadline=start+plan['queue_budget']['absolute_seconds'];uuid=plan['preferred_gpu_uuid'];completed=[]
    write(run/'queue_status.json',dict(status='running',plan=artifact(plan_path),completed_pairs=[],budget=plan['queue_budget']))
    try:
        with (Path('/tmp')/('itm-b0-'+uuid+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for index,seed_plan in enumerate(plan['seeds']):
                seed=seed_plan['seed']
                directory=run/str(seed);directory.mkdir()
                context=dict(plan=artifact(plan_path),gpu_uuid=uuid,seed=seed,deadline_monotonic=min(deadline,time.monotonic()+plan['queue_budget']['per_pair_seconds']),
                    status_path=str(directory/'worker_status.json'),baseline_required=False,
                    authorization='user_standing_GPU_delegation_and_continue_experiments_20261014')
                write(directory/'execution.json',context)
                def check():
                    if time.monotonic()>=context['deadline_monotonic']:raise TimeoutError('Pair parent deadline')
                preflight_gpu(uuid,evidence_dir=directory/'preflight',check=check)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
                command=[sys.executable,str(Path(__file__).resolve()),'worker','--plan',str(plan_path),'--context',str(directory/'execution.json'),'--output',str(directory/'artifacts')]
                with (directory/'worker.log').open('x') as log:
                    child=subprocess.Popen(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    try:code=child.wait(timeout=max(.01,context['deadline_monotonic']-time.monotonic()))
                    except BaseException:child.kill();child.wait();raise
                state=read(directory/'worker_status.json')
                if code or state['status']!='completed':raise RuntimeError(f'Paired worker failed for{seed}: {code}')
                completed.append(dict(seed=seed,status=artifact(directory/'worker_status.json')))
                write(run/'queue_status.json',dict(status='running',plan=artifact(plan_path),completed_pairs=completed,elapsed_seconds=time.monotonic()-start,budget=plan['queue_budget']))
            write(run/'queue_status.json',dict(status='completed',plan=artifact(plan_path),completed_pairs=completed,elapsed_seconds=time.monotonic()-start,budget=plan['queue_budget']))
            path=Path(plan['analysis_directory'])/'live.json';live=read(path);live.update(status='completed',queue=artifact(run/'queue_status.json'));write(path,live)
    except BaseException as error:
        write(run/'queue_status.json',dict(status='failed',completed_pairs=completed,elapsed_seconds=time.monotonic()-start,failure=dict(type=type(error).__name__,message=str(error))));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);actions=parser.add_subparsers(dest='action',required=True)
    p=actions.add_parser('prepare');p.add_argument('--output',type=Path,required=True);p.add_argument('--stage',choices=['probe','formal'],required=True)
    p=actions.add_parser('execute');p.add_argument('--plan',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p=actions.add_parser('worker')
    for name in ('plan','context','output'):p.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.output.resolve(),args.stage)
    elif args.action=='execute':execute(args.plan.resolve(),args.run.resolve())
    else:worker(args.plan.resolve(),args.context.resolve(),args.output.resolve())
