#!/usr/bin/env python3
"""Three seeded, paired head-only reference ablations with fixed validation/previews.

Each pair is one bounded worker. Historical checkpoints/data are read-only.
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
ARMS={'absolute':'none','delta':'static_delta'}
PREVIEWS=('001539','002137','014437','012696')
DATA=ROOT/'outputs/itm_rework/data/publication_inputs_20261014_v1/dataset.json'
ANALYSIS=ROOT/'outputs/itm_rework/analysis/publication-head-reference-20261014-v1'


def head_schedule(records, epochs, seed):
    train=sorted((r for r in records if r['split']=='train'),key=lambda r:r['motion_id'])
    if not train or any(not r['training_admissible'] for r in train):raise ValueError('Training admission required')
    other={r['source_group_id'] for r in records if r['split']!='train'}
    if other & {r['source_group_id'] for r in train}:raise ValueError('Source split overlap')
    rng=np.random.RandomState(seed);rows=[]
    for epoch in range(1,epochs+1):
        for index in rng.permutation(len(train)):
            rows.append(dict(exposure=len(rows)+1,epoch=epoch,motion_id=train[index]['motion_id'],sensor_config='head',
                timestep=int(rng.randint(1000)),noise_seed=int(rng.randint(2**31-1)),encoder_seed=int(rng.randint(2**31-1)),
                text_present=bool(rng.rand()>=.1),imu_present=bool(rng.rand()>=.1)))
    return rows


def same_zero_bias_training(model):
    configure_control_training(model)
    for adapter in model.seqTransEncoder.adapters:
        if adapter.bias is None or torch.count_nonzero(adapter.bias).item():raise ValueError('Fixed zero bias required in both arms')
        adapter.bias.requires_grad_(False)
    return [p for p in model.parameters() if p.requires_grad]


def fixed_validation(records, priority):
    chosen=sorted((r for r in records if r['split']=='val' or r['motion_id'] in priority),key=lambda r:(r['split'],r['motion_id']))
    rows=[]
    for r in chosen:
        for t in (100,400,700,900):
            address=f"publication-head-validation-v1:{r['motion_id']}:{t}"
            seed=int(hashlib.sha256(address.encode()).hexdigest()[:8],16)%(2**31-1)
            rows.append(dict(motion_id=r['motion_id'],split=r['split'],timestep=t,noise_seed=seed,text_present=True,imu_present=True))
    return rows


def prepare(output):
    if output.exists() or ANALYSIS.exists():raise FileExistsError('Fresh protocol and analysis identity required')
    dataset=read(DATA)
    admission=read(ROOT/'docs/itm_rework/protocol/publication_dataset_20261014_v2/delivery_audit.json')
    if dataset['data_counts']!=dict(train=1280,val=157) or admission['status']!='passed':raise ValueError('Verified1280/157 inputs required')
    records={r['motion_id']:r for r in dataset['records']}
    old=read(ROOT/'docs/itm_rework/protocol/b0_correction_20260926_v1/design.json')['common']
    common=dict(backbone=old['backbone'],training_input_provenance=dict(payload=dict(artifacts=dict(mdm_args=old['training_input_provenance']['payload']['artifacts']['mdm_args']))))
    initial_old=torch.load(ROOT/'outputs/itm_rework/method/correction_implementation_20260927_v1/initial.pt',map_location='cpu',weights_only=True)
    config=MDMIMUControlConfig(**initial_old['control_config'])
    output.mkdir(parents=True);ANALYSIS.mkdir(parents=True)
    review=dict(dataset=artifact(DATA),user_feedback='数据看起来都没问题，如果不需要我做什么的话，就继续推进实验',
        interpretation='User overall visual feedback and instruction to continue; no per-source review records supplied.',
        per_source_semantic_status_unchanged=True,training_authorized=True,formal_test_admission=False)
    write(output/'user_data_feedback.json',review)
    manifest=read(ROOT/'outputs/itm_rework/analysis/publication-data-20261014-v1/manifest.json')
    priority={r['motion_id'] for r in manifest['cases'] if r['split']=='train' and r['review_priority']}
    validation=fixed_validation(dataset['records'],priority)
    assert len(priority)==128 and len(validation)==1140
    write(output/'validation_schedule.json',validation)
    preview=[]
    pairs={r['motion_id']:r for r in __import__('itm.data.manifest',fromlist=['read_jsonl']).read_jsonl(verify(dataset['pairs']))}
    for mid in PREVIEWS:
        r=records[mid];assert r['split']=='val'
        path=verify(pairs[mid]['original_caption_artifact'])
        caption=parse_timed_caption([s for s in path.read_text().splitlines() if s.strip()][r['caption_index']])
        assert caption.text==r['text']
        tokens,length,original=text_tokens(caption.tokens)
        preview.append(dict(motion_id=mid,caption=r['text'],source_group_id=r['source_group_id'],frames=r['frames'],
            input=r['input'],tokens=tokens,caption_length=length,original_tokens=original,caption_source=artifact(path)))
    seeds=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        encoder=make_imu_control_encoder(config)
        state=dict(control_config=asdict(config),imu_encoder=encoder.state_dict(),
            adapters={f'{layer}.{name}':torch.zeros(shape) for layer in range(8) for name,shape in [('weight',(512,512)),('bias',(512,))]},
            initialization_seed=seed)
        torch.save(state,output/f'initial-{seed}.pt')
        rows=head_schedule(dataset['records'],100,seed)
        assert len(rows)==128000
        # JSONL keeps the frozen schedule compact and independently auditable.
        schedule=output/f'schedule-{seed}.jsonl'
        schedule.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
        seeds.append(dict(seed=seed,initial=artifact(output/f'initial-{seed}.pt'),schedule=artifact(schedule),
            initial_encoder_sha256={k:array_sha(v) for k,v in state['imu_encoder'].items()},
            head_exposures=128000,head_present_exposures=sum(r['imu_present'] for r in rows),
            text_present_exposures=sum(r['text_present'] for r in rows)))
    assert len({s['initial_encoder_sha256']['fusion.0.weight'] for s in seeds})==3
    semantic=read(ROOT/'docs/itm_rework/protocol/head32_semantics_20261014_v2/plan.json')
    dependencies=[Path(__file__),ROOT/'tests/test_publication_head_ablation.py',ROOT/'scripts/run_mdm_correction_worker.py',
        ROOT/'scripts/train_mdm_imu_control.py',ROOT/'scripts/run_expanded_canonical_training.py',
        ROOT/'scripts/itm_contended_gpu_preflight.py',ROOT/'scripts/analyze_head_condition_contribution.py',
        ROOT/'scripts/evaluate_head_semantics.py',ROOT/'src/itm/metrics/canonical_b0.py',ROOT/'src/itm/metrics/sensor_relative.py',
        ROOT/'src/itm/metrics/humanml_semantics.py',Path('/home/a200/.cache/clip/ViT-B-32.pt')]
    for folder in ('src/itm/models','src/itm/backbones','src/itm/data','outputs/mdm/runtime_root'):
        dependencies.extend((ROOT/folder).rglob('*.py'))
    inputs=[r['input'] for r in dataset['records']]
    expected=[artifact(p) for p in sorted(set(dependencies))]+list(semantic['assets'].values())
    for a in inputs+expected+[common['backbone'],common['training_input_provenance']['payload']['artifacts']['mdm_args']]:verify(a)
    plan=dict(version='publication-head-reference-ablation-v1',dataset=artifact(DATA),data_admission=artifact(ROOT/'docs/itm_rework/protocol/publication_dataset_20261014_v2/delivery_audit.json'),
        user_feedback=artifact(output/'user_data_feedback.json'),common=common,control_config=asdict(config),arms=ARMS,seeds=seeds,
        updates_per_arm=8000,epochs_per_arm=100,batch_size=16,checkpoint_updates=list(range(0,8001,800)),
        optimizer=dict(lr=5e-5,weight_decay=.01,betas=[.9,.999],eps=1e-8),gradient_clip_norm=1.,
        objective='Uniform normalized x0 MSE over263 dimensions and each true-length clip; equal weight for16 clips per update.',
        control='Only reference subtraction differs; both arms train head slot4, ordered temporal encoding, all8 adapters, frozen zero bias.',
        validation=artifact(output/'validation_schedule.json'),validation_scope='128 stratified train and all157val × fixed t100/400/700/900; paired conditions; same fixed noise across every seed/checkpoint.',
        previews=preview,preview_sampling_seed=20261112,preview_updates=list(range(800,8001,800)),
        preview_scope='Four pre-selected development val sources, one addressed sample each; no FID/R-precision/MM or full-population claim.',
        semantic_assets=semantic['assets'],mdm_root=semantic['mdm_root'],precision='StrictFP32; TF32 disabled; deterministic cuDNN; independent dropout addresses.',
        snapshot_selection='Final8000updates by budget; validation and previews do not select checkpoints or change design.',
        counts_per_pair=dict(training_updates=16000,training_exposures=256000,validation_examples=25080,
            preview_samples=80,baseline_samples_first_seed=4,caption_batches=23,caption_examples=1437,
            encoder_calls=421740,mdm_training_calls=256000,mdm_validation_calls=25080,mdm_preview_calls=80000),
        queue_budget=dict(seed_pairs=3,absolute_seconds=21600,per_pair_seconds=7200,memory_bytes=8*1024**3,
            training_updates=48000,training_exposures=768000,validation_examples=75240,preview_samples=240,MDM_baseline_samples=4,
            first_failure_stop=True,automatic_failure_retry=False),
        preferred_gpu_uuid='GPU-43c2f925-db05-c655-bb46-25196d0627d6',analysis_directory=str(ANALYSIS),
        input_artifacts=inputs,expected_artifacts=expected,
        scientific_limits=['Development validation only; per-source human semantics remain pending.',
            'GT canonical coordinates are offline mapping, not device calibration.',
            'Head joint/contact/floor measures are proxies; sensor closure not certified.',
            'Three training seeds, fixed preview seed only; full3-repeat sampling and conditionalMM are separate queues.'])
    write(output/'plan.json',plan)
    write(ANALYSIS/'live.json',dict(title='步骤4 · 单头绝对编码／参照差分同预算重训',status='prepared',plan=artifact(output/'plan.json'),
        seeds=list(SEEDS),points=[],progress=None,previews=preview,notes=plan['scientific_limits']))
    print(dict(seeds=3,arms=2,updates_per_arm=8000,validation_examples=75240,preview_samples=240),flush=True)


class PairGuard:
    def __init__(self,context,plan):
        self.context,self.plan=context,plan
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
    def persist(self):write(self.context['status_path'],self.state)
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
    payload=dict(checkpoint_schema='publication-head-control-v1',control_config=dict(plan['control_config'],reference_mode=ARMS[arm]),
        imu_encoder=encoder.state_dict(),adapters=controlled.adapters.state_dict(),seed=seed,arm=arm,updates=update,
        head_exposures=update*16,plan=artifact(plan_path),dataset=plan['dataset'],imu_normalization=read(verify(plan['dataset']))['normalization'],
        frozen_parameters_verified=True,adapter_bias_frozen_zero=True,semantic_admission=False)
    if update==8000:payload['optimizer']=optimizer.state_dict()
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
            values=load_model(SimpleNamespace(common=plan['common'],mean=mean,std=std),state,'cuda:0')
            model,diffusion,controlled,encoder,original,handles,backbone=values
            parameters=same_zero_bias_training(model)
            frozen={n:array_sha(p) for n,p in model.named_parameters() if not p.requires_grad}
            optimizer=torch.optim.AdamW(parameters,**dict(plan['optimizer'],betas=tuple(plan['optimizer']['betas'])))
            model.register_forward_pre_hook(guard.forward)
            encoder.register_forward_pre_hook(lambda module,args:guard.bump('encoder_calls'))
            models[arm]=dict(model=model,diffusion=diffusion,controlled=controlled,encoder=encoder,original=original,handles=handles,
                backbone=backbone,optimizer=optimizer,parameters=parameters,frozen=frozen)
            logs[arm]=(output/(arm+'-updates.jsonl')).open('x')
        assert models['absolute']['frozen']==models['delta']['frozen']
        for group in ('encoder','controlled'):
            a=models['absolute'][group] if group=='encoder' else models['absolute'][group].adapters
            b=models['delta'][group] if group=='encoder' else models['delta'][group].adapters
            assert {k:array_sha(v) for k,v in a.state_dict().items()}=={k:array_sha(v) for k,v in b.state_dict().items()}
        write(output/'initialization_check.json',dict(seed=seed,paired_tensor_identity=True,frozen_bias=True,
            frozen_parameter_hashes=models['absolute']['frozen'],trainable_parameters={a:sum(p.numel() for p in m['parameters']) for a,m in models.items()}))
        texts={};model=models['absolute']['model'];model.eval()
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
                _,y=batch_inputs([item],[row],'cuda:0');y['text_embed']=texts[mid]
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
        baseline=context.get('baseline')
        for update in plan['checkpoint_updates']:
            if update:
                for m in models.values():same_zero_bias_training(m['model'])
                guard.state['phase']='training';guard.publish()
                for offset in range((update-800)*16,update*16,16):
                    group=schedule[offset:offset+16]
                    for arm,m in models.items():
                        guard.state['active_arm']=arm;m['optimizer'].zero_grad(set_to_none=True);losses=[];noise_hashes=[]
                        for row in group:
                            item=data[row['motion_id']];x0,y=batch_inputs([item],[row],'cuda:0')
                            y['text_embed']=torch.where(y['text_condition_present'][None,:,None],texts[row['motion_id']],0)
                            y['imu_control'],y['imu_condition_present']=encode_control(m['encoder'],y,mode=ARMS[arm],seed=row['encoder_seed']);y['imu_control_mode']=ARMS[arm]
                            noise=np.random.RandomState(row['noise_seed']).standard_normal(tuple(x0.shape)).astype(np.float32);noise_hashes.append(array_sha(noise))
                            t=torch.tensor([row['timestep']],device='cuda:0');xt=m['diffusion'].q_sample(x0,t,noise=torch.from_numpy(noise).to('cuda:0'))
                            prediction=m['model'](xt,m['diffusion']._scale_timesteps(t),y=y);loss=(prediction-x0).square().mean()
                            if prediction.dtype!=torch.float32 or not torch.isfinite(loss):raise FloatingPointError('Training loss')
                            if loss.requires_grad:(loss/16).backward()
                            losses.append(float(loss.detach()));guard.bump('training_exposures')
                        norm=torch.nn.utils.clip_grad_norm_(m['parameters'],1.)
                        if not torch.isfinite(norm):raise FloatingPointError('Gradient')
                        m['optimizer'].step();guard.state['updates'][arm]+=1
                        logs[arm].write(json.dumps(dict(update=guard.state['updates'][arm],epoch=group[0]['epoch'],first_exposure=group[0]['exposure'],
                            last_exposure=group[-1]['exposure'],loss=float(np.mean(losses)),clip_norm=float(norm),per_sequence_mse=losses,noise_sha256=noise_hashes))+'\n')
                    if guard.state['updates']['delta']%50==0:
                        for stream in logs.values():stream.flush()
                        guard.publish();print('seed',seed,'paired updates',guard.state['updates'],'phase training',flush=True)
            point=dict(seed=seed,update=update,head_exposures_per_arm=update*16,validation={},methods={},checkpoints={})
            for arm,m in models.items():
                point['checkpoints'][arm]=checkpoint(m['model'],m['encoder'],m['controlled'],m['optimizer'],plan,plan_path,seed,arm,update,output,m['frozen'],guard)
                point['validation'][arm]=validate(arm,update)
            if update==0:
                assert point['validation']['absolute']['train']==point['validation']['delta']['train']
                assert point['validation']['absolute']['val']==point['validation']['delta']['val']
                if context['baseline_required']:
                    baseline=generate('absolute',0,point['checkpoints']['absolute'],baseline=True)
                    write(output/'baseline.json',baseline)
                else:baseline=read(verify(baseline))
            else:
                for arm in ARMS:point['methods'][arm]=generate(arm,update,point['checkpoints'][arm])
            point['methods']['MDM']=baseline
            point_path=output/f'point-{update:04d}.json';write(point_path,point)
            directory=Path(plan['analysis_directory']);public_path=directory/str(seed)/f'point-{update:04d}.json';write(public_path,point)
            live=read(directory/'live.json');live['points'].append(dict(seed=seed,update=update,path=str(public_path.relative_to(directory)),
                validation=point['validation'],methods={a:dict(means=v['means'],valid_n=v['valid_n'],case_directory=v['case_directory']) for a,v in point['methods'].items()},
                checkpoints=point['checkpoints']));write(directory/'live.json',live)
            guard.publish();print('published seed',seed,'update',update,'validation',point['validation'],flush=True)
        for stream in logs.values():stream.flush()
        expected=plan['counts_per_pair']
        for key in ('training_exposures','validation_examples','encoder_calls','mdm_training_calls','mdm_validation_calls','caption_batches','caption_examples'):
            if guard.state[key]!=expected[key]:raise ValueError('Incomplete '+key)
        if guard.state['mdm_preview_calls']!=80000+(4000 if context['baseline_required'] else 0):raise ValueError('Incomplete sampling forwards')
        if guard.state['preview_samples']!=80+(4 if context['baseline_required'] else 0):raise ValueError('Incomplete previews')
        if guard.state['updates']!={a:8000 for a in ARMS}:raise ValueError('Incomplete paired updates')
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
            for index,seed in enumerate(SEEDS):
                directory=run/str(seed);directory.mkdir()
                context=dict(plan=artifact(plan_path),gpu_uuid=uuid,seed=seed,deadline_monotonic=min(deadline,time.monotonic()+plan['queue_budget']['per_pair_seconds']),
                    status_path=str(directory/'worker_status.json'),baseline_required=index==0,
                    authorization='user_standing_GPU_delegation_and_continue_experiments_20261014')
                if index:context['baseline']=artifact(run/str(SEEDS[0])/'artifacts/baseline.json')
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
    p=actions.add_parser('prepare');p.add_argument('--output',type=Path,required=True)
    p=actions.add_parser('execute');p.add_argument('--plan',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    p=actions.add_parser('worker')
    for name in ('plan','context','output'):p.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    if args.action=='prepare':prepare(args.output.resolve())
    elif args.action=='execute':execute(args.plan.resolve(),args.run.resolve())
    else:worker(args.plan.resolve(),args.context.resolve(),args.output.resolve())
