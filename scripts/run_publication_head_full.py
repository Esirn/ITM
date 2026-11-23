#!/usr/bin/env python3
"""Frozen3297-sample head comparison, incremental analysis and completion receipt."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from itm.models.mdm_correction import ROOT, artifact, verify, read, array_sha, encode_control
from itm.models.mdm_imu_control import make_text_imu_guidance_model
from itm.models.mdm_sampling import sample_addressed_ddpm
from itm.metrics.canonical_b0 import evaluate_motion
from itm.metrics.sensor_relative import evaluate_sensor_relative
from itm.metrics.humanml_semantics import evaluator_features, padded_motion, restore_embedding_order, text_tokens
from itm.data.manifest import read_jsonl
from itm.data.caption_time import parse_timed_caption
from run_expanded_canonical_training import write
from run_mdm_correction_worker import load_model, batch_inputs
from evaluate_head_semantics import load_evaluator
from analyze_head_condition_contribution import quality_proxy
from itm_contended_gpu_preflight import preflight_gpu
from publication_head_full_metrics import retrieval_groups, retrieval_scores, fid_low_rank, metric_mean, seed_aggregate

TRAIN = ROOT / 'docs/itm_rework/protocol/publication_head_reference_ablation_20261014_v1/plan.json'
REGISTRY = ROOT / 'docs/itm_rework/protocol/ACTIVE_HEAD_METHOD_20261014.json'
ANALYSIS = ROOT / 'outputs/itm_rework/analysis/publication-head-full-20261014-v1'
SEEDS = (20261012, 20261013, 20261014)
SAMPLES = (20261112, 20261113, 20261114)
MODES = dict(absolute='none', delta='static_delta', MDM='none')


def job_matrix():
    jobs = []
    for sampling_seed in SAMPLES:
        rows = [('MDM', None)] + [(arm, seed) for seed in SEEDS for arm in ('absolute', 'delta')]
        for arm, seed in rows:
            jobs.append(dict(id=f'{arm}-{seed or 0}-{sampling_seed}', arm=arm, training_seed=seed, sampling_seed=sampling_seed))
    return jobs


def prepare(output):
    if output.exists() or ANALYSIS.exists():
        raise FileExistsError('Fresh full-comparison identity required')
    training, registry = read(TRAIN), read(REGISTRY)
    assert artifact(TRAIN) == registry['training_plan']
    dataset = read(verify(training['dataset']))
    assert dataset['data_counts'] == dict(train=1280, val=157)
    records = sorted((r for r in dataset['records'] if r['split'] == 'val'), key=lambda r:r['motion_id'])
    assert len(records) == len({r['source_group_id'] for r in records}) == 157
    assert not {r['source_group_id'] for r in records} & {r['source_group_id'] for r in dataset['records'] if r['split'] == 'train'}
    pairs = {r['motion_id']: r for r in read_jsonl(verify(dataset['pairs']))}
    output.mkdir(parents=True); ANALYSIS.mkdir(parents=True)
    examples = []
    for record in records:
        path = verify(pairs[record['motion_id']]['original_caption_artifact'])
        caption = parse_timed_caption([line for line in path.read_text().splitlines() if line.strip()][record['caption_index']])
        assert caption.text == record['text'] and (caption.start, caption.end) == (0., 0.)
        tokens, length, original = text_tokens(caption.tokens)
        with np.load(verify(record['input']), allow_pickle=False) as z:
            a, r = z['acceleration'][:, 4], z['orientation'][:, 4].astype(np.float64)
            theta = np.arccos(np.clip((np.einsum('tij,ij->t', r, r[0])-1)/2, -1, 1))*180/np.pi
            row = dict(motion_id=record['motion_id'], caption=record['text'], caption_index=record['caption_index'],
                frames=record['frames'], source_group_id=record['source_group_id'], input=record['input'],
                caption_source=artifact(path), tokens=tokens, caption_length=length, original_token_count=original,
                acceleration_RMS_m_s2=float(np.sqrt(np.mean(np.sum(a.astype(np.float64)**2, axis=-1)))),
                orientation_RMS_from_initial_deg=float(np.sqrt(np.mean(theta**2))),
                normalized_reference_distance_RMS=float(np.sqrt(np.mean((z['imu'][:,4]-z['reference'][:,4]).astype(np.float64)**2))),
                semantic_review=record['semantic_review'])
            examples.append(row)
            write(ANALYSIS/'GT'/(record['motion_id']+'.json'), dict(**row, arm='GT', fps=20,
                motion=z['gt'].tolist(), timestamps=z['timestamps'].tolist(), head_acceleration=a.tolist(), metrics={}))
    rng = np.random.RandomState(20261213)
    diversity = dict(first=rng.choice(157,150,replace=False).tolist(), second=rng.choice(157,150,replace=False).tolist())
    low_a = float(np.quantile([r['acceleration_RMS_m_s2'] for r in examples], .25))
    low_r = float(np.quantile([r['orientation_RMS_from_initial_deg'] for r in examples], .25))
    jobs = job_matrix()
    for job in jobs:
        seed = str(job['training_seed'] or SEEDS[0])
        job['checkpoint'] = registry['historical_reference_difference_checkpoints' if job['arm']=='delta' else 'checkpoints'][seed]
    dependencies = training['expected_artifacts'] + [artifact(Path(__file__)), artifact(ROOT/'scripts/publication_head_full_metrics.py'),
        artifact(ROOT/'tests/test_publication_head_full.py'), artifact(REGISTRY), artifact(TRAIN)]
    for a in dependencies + [j['checkpoint'] for j in jobs] + [r['input'] for r in examples]:verify(a)
    plan = dict(version='publication-head-full-v1', training_plan=artifact(TRAIN), method_registry=artifact(REGISTRY),
        dataset=training['dataset'], common=training['common'], semantic_assets=training['semantic_assets'], mdm_root=training['mdm_root'],
        examples=examples, jobs=jobs, training_seeds=list(SEEDS), sampling_seeds=list(SAMPLES),
        sampling=dict(steps=1000, sampler='addressed-DDPM', clip_denoised=False, text_scale=2.5, imu_scale=1., joint_scale=1.,
            branches=4, branch_execution='batched', group='publication-head-val-{motion_id}',
            caption_cache='All1437 dataset captions sorted by motion_id in chunks64, identical to training previews; native CLIP truncation retained.',
            precision='StrictFP32, matmul/cudnn TF32 disabled, deterministic cuDNN, no frame padding'),
        retrieval=dict(groups=retrieval_groups(157), query_sources=157, candidate_count=32,
            scope='Official32-candidate text-to-motion ranking; final29 queries get3 fixed other-source filler candidates. Filler queries excluded; every source queried once. Task-specific population, not standard benchmark score.'),
        diversity=diversity, subgroups=dict(low_acceleration_threshold_m_s2=low_a, low_orientation_threshold_deg=low_r,
            selection='Bottom quartiles of GT inputs frozen before generation; low acceleration is not proof of static motion.'),
        budget=dict(samples=3297, samples_per_job=157, jobs=21, mdm_calls=3297000, branch_examples=13188000,
            encoder_calls=4239, training_updates=0, caption_batches=483, caption_examples=30177,
            semantic_batches=210, absolute_seconds=36000, per_job_seconds=2400, memory_bytes=8*1024**3,
            first_failure_stop=True, automatic_failure_retry=False),
        preferred_gpu_uuid=training['preferred_gpu_uuid'], analysis_directory=str(ANALYSIS), expected_artifacts=dependencies,
        scientific_limits=['All157 development validation sources; no test or held-out-subject claim.',
            'One final8000-update checkpoint per training seed, no best-of sampling or preview selection.',
            'World head / relative head / whole-body paired errors reported separately; accelerometer cannot identify initial velocity.',
            'Head joint / GT contact / floor are proxies, not sensor-mount closure. Jumping is not labelled an airborne failure.',
            'ConditionalMultimodality32x10 is a separate queue and remains uncomputed; no clipped-body FID.',
            'Full-val FID has157 sources and covariance rank at most156; no direct standard-benchmark comparison.',
            'MDM has3 sampling repeats and no independent training seeds; never counted as9 independent runs.'],
        retention_decision=dict(status='pending_user_after_completion', user_instruction='完整对照预计6小时的话，做一下也可以，做完记得提醒我决定是否保留差分模型',
            retain_both_until_decision=True, completion_message='完整对照已完成。请决定：保留参照差分作为后续候选，还是主方法只采用绝对编码、差分仅留作历史消融？',
            delivery='Persistent frontend completion card, downloadable decision-pending receipt; browser notification only on user opt-in. No available offline conversation push tool.'))
    write(output/'plan.json',plan)
    write(ANALYSIS/'live.json',dict(title='步骤5 · 完整157val绝对编码／参照差分对照',status='prepared',plan=artifact(output/'plan.json'),
        examples=examples,training_seeds=list(SEEDS),sampling_seeds=list(SAMPLES),passes=[],summary={},progress=None,
        completed_samples=0,total_samples=3297,decision=plan['retention_decision'],notes=plan['scientific_limits']))
    print(json.dumps(dict(samples=3297,jobs=21,validation_sources=157,training_updates=0),ensure_ascii=False),flush=True)


class FullGuard:
    def __init__(self, context, plan):
        self.context,self.plan=context,plan
        self.state=dict(status='running',phase='loading',job=context['job'],samples=0,mdm_calls=0,encoder_calls=0,
            caption_batches=0,caption_examples=0,semantic_batches=0,decodes=0,peak_allocated_bytes=0)
        self.persist()
    def check(self):
        if time.monotonic()>=self.context['deadline_monotonic']:raise TimeoutError('Full-comparison worker deadline')
        if torch.cuda.is_initialized():
            peak=torch.cuda.max_memory_allocated();self.state['peak_allocated_bytes']=max(peak,self.state['peak_allocated_bytes'])
            if peak>self.plan['budget']['memory_bytes']:raise MemoryError('Full-comparison memory cap')
    def forward(self,module,args):
        self.state['mdm_calls']+=1
        if self.state['mdm_calls']>157000:raise RuntimeError('MDM call cap')
    def encoder_forward(self,module,args):self.state['encoder_calls']+=1
    def before_denoise(self,case,step,examples):
        self.check()
        if examples != 4:raise ValueError('Exactly four guidance branches required')
    def ensure_finite(self,value,stage):
        if isinstance(value,dict):
            for v in value.values():self.ensure_finite(v,stage)
        elif torch.is_tensor(value) and not torch.isfinite(value).all():raise FloatingPointError(stage)
    def persist(self):write(self.context['status_path'],self.state)
    def publish(self):
        self.persist(); path=Path(self.plan['analysis_directory'])/'live.json';live=read(path)
        live.update(progress=self.state, completed_samples=self.context['previous_samples']+self.state['samples'])
        write(path,live)


def co_embeddings(evaluator,vectorizer,examples,features,means,guard):
    texts,motions=[],[]
    for start in range(0,len(examples),32):
        selected=examples[start:start+32]
        lengths=np.array([r['frames'] for r in selected]);caps=np.array([r['caption_length'] for r in selected])
        words=np.stack([np.stack([vectorizer[t][0] for t in r['tokens']]).astype(np.float32) for r in selected])
        pos=np.stack([np.stack([vectorizer[t][1] for t in r['tokens']]).astype(np.float32) for r in selected])
        values=np.stack([padded_motion(evaluator_features(f,*means),r['frames']) for f,r in zip(features[start:start+32],selected)])
        c=np.argsort(caps)[::-1].copy();m=np.argsort(lengths[c])[::-1].copy()
        with torch.inference_mode():
            a,b=evaluator.get_co_embeddings(torch.from_numpy(words[c]),torch.from_numpy(pos[c]),torch.from_numpy(caps[c]),
                torch.from_numpy(values[c]),torch.from_numpy(lengths[c]))
        texts.append(restore_embedding_order(a.numpy(),c,m));motions.append(restore_embedding_order(b.numpy(),c,m))
        guard.state['semantic_batches']+=1;guard.check()
    return np.concatenate(texts),np.concatenate(motions)


def worker(plan_path,context_path,output):
    plan,context=read(plan_path),read(context_path);guard=FullGuard(context,plan)
    try:
        if artifact(plan_path)!=context['plan'] or os.environ.get('CUDA_VISIBLE_DEVICES')!=context['gpu_uuid']:
            raise ValueError('Frozen plan / physical GPU identity mismatch')
        for a in plan['expected_artifacts']:verify(a)
        job=context['job'];arm=job['arm'];mode=MODES[arm]
        torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
        torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.manual_seed(job['training_seed'] or SEEDS[0]);np.random.seed(job['sampling_seed'])
        dataset=read(verify(plan['dataset']));examples=plan['examples'];data={}
        for r in examples:
            with np.load(verify(r['input']),allow_pickle=False) as z:
                data[r['motion_id']]={k:z[k].copy() for k in ('motion','gt','imu','reference','timestamps')}
            data[r['motion_id']].update(text=r['caption'],sensor_mask=np.array([False,False,False,False,True,False]))
        mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ('motion_mean','motion_std')]
        state=torch.load(verify(job['checkpoint']),map_location='cpu',weights_only=True)
        if state['updates']!=8000 or state['control_config']['reference_mode']!=mode or not state['adapter_bias_frozen_zero']:
            raise ValueError('Final budget checkpoint identity required')
        model,diffusion,controlled,encoder,original,handles,backbone=load_model(SimpleNamespace(common=plan['common'],mean=mean,std=std),state,'cuda:0')
        model.eval()
        for p in model.parameters():p.requires_grad_(False)
        for a in controlled.adapters:
            if a.bias is None or torch.count_nonzero(a.bias).item():raise ValueError('Zero adapter bias required')
        del state
        model.register_forward_pre_hook(guard.forward);encoder.register_forward_pre_hook(guard.encoder_forward)
        output.mkdir(parents=True,exist_ok=False)
        public=Path(plan['analysis_directory'])/'cases'/job['id'];public.mkdir(parents=True,exist_ok=False)
        guard.state['phase']='caption_cache';guard.publish();cache={}
        ordered=sorted(dataset['records'],key=lambda r:r['motion_id'])
        with torch.inference_mode():
            for start in range(0,len(ordered),64):
                rows=ordered[start:start+64];embed=model.encode_text([r['text'] for r in rows]).detach()
                guard.ensure_finite(embed,'CLIP cache');guard.state['caption_batches']+=1;guard.state['caption_examples']+=len(rows)
                for i,r in enumerate(rows):
                    if r['motion_id'] in data:cache[r['motion_id']]=embed[:,i:i+1].clone()
        guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original);guided.eval()
        features=[];rows=[];guard.state['phase']='sampling';guard.publish()
        for r in examples:
            mid=r['motion_id'];item=data[mid]
            # This assembly consumes length and conditioning only; no GT features reach MDM.
            condition=dict(item,motion=np.zeros((r['frames'],263),dtype=np.float32))
            _,y=batch_inputs([condition],[dict(text_present=True,imu_present=arm!='MDM')],'cuda:0');y['text_embed']=cache[mid]
            if arm=='MDM':y['imu_control']=torch.zeros((1,r['frames'],512),device='cuda:0')
            else:
                with torch.inference_mode():y['imu_control'],y['imu_condition_present']=encode_control(encoder,y,mode=mode)
            y['imu_control_mode']=mode;y.pop('imu_reference')
            y.update(text_scale=2.5,imu_scale=1.,joint_scale=1.,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
            generated,random=sample_addressed_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],
                sample_seed=job['sampling_seed'],backbone_id=plan['common']['backbone']['sha256'],run_guard=guard)
            joints=backbone.decode_motion(generated);guard.ensure_finite(joints,'Decoded motion')
            motion=joints[0].cpu().numpy();f=generated[0,:,0].T.cpu().numpy();features.append(f)
            contact=np.rint((item['motion']*std+mean)[:,-4:]).astype(bool)
            assert np.allclose((item['motion']*std+mean)[:,-4:],contact,atol=2e-5)
            metrics=evaluate_motion(motion,item['gt'],'head');metrics.update(evaluate_sensor_relative(motion,item['gt'],'head'))
            metrics={k:v for k,v in metrics.items() if isinstance(v,(float,int)) and not isinstance(v,bool)}
            metrics.update(quality_proxy(motion,contact))
            path=output/(mid+'.npz')
            np.savez_compressed(path,normalized_humanml263=generated.cpu().numpy(),motion=motion[None],frame_mask=np.ones((1,r['frames']),bool))
            metadata=dict(arm=arm,training_seed=job['training_seed'],sampling_seed=job['sampling_seed'],motion_id=mid,
                checkpoint=job['checkpoint'],input=r['input'],random_plans=random,text_embedding_sha256=array_sha(cache[mid]),
                source=artifact(path),metrics=metrics)
            write(path.with_suffix('.json'),metadata)
            write(public/(mid+'.json'),dict(arm=arm,motion_id=mid,motion=motion.tolist(),metrics=metrics,provenance=metadata))
            rows.append(metadata);guard.state['samples']+=1;guard.state['decodes']+=1
            guard.state['active_case']=mid;guard.publish()
            print(job['id'],mid,guard.state['samples'],'/157',flush=True)
        guard.state['phase']='semantic_evaluation';guard.publish()
        evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'))
        means=[mean,std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
        gt_text,gt_motion=co_embeddings(evaluator,vectorizer,examples,[data[r['motion_id']]['motion'] for r in examples],means,guard)
        text,embedding=co_embeddings(evaluator,vectorizer,examples,features,means,guard)
        np.testing.assert_allclose(text,gt_text,atol=2e-5,rtol=2e-5)
        matching,ranks=retrieval_scores(text,embedding,plan['retrieval']['groups'])
        for i,row in enumerate(rows):
            row['metrics'].update(matching_score=float(matching[i]),R_precision_top1_32candidate=float(ranks[i]<=1),
                R_precision_top2_32candidate=float(ranks[i]<=2),R_precision_top3_32candidate=float(ranks[i]<=3),retrieval_rank_32candidate=int(ranks[i]))
            write(output/(row['motion_id']+'.json'),row)
            page=read(public/(row['motion_id']+'.json'));page['metrics']=row['metrics'];page['provenance']=row;write(public/(row['motion_id']+'.json'),page)
        metrics=metric_mean([r['metrics'] for r in rows])
        fid=fid_low_rank(gt_motion,embedding)
        div=plan['diversity'];diversity=float(np.linalg.norm(embedding[div['first']].astype(np.float64)-embedding[div['second']].astype(np.float64),axis=-1).mean())
        metrics['FID_fullbody']=dict(mean=fid,valid_sources=157,total_sources=157)
        metrics['Diversity_150pairs']=dict(mean=diversity,valid_sources=157,total_sources=157,pairs=150)
        np.savez_compressed(output/'embeddings.npz',text=text,generated=embedding,GT=gt_motion,ids=np.array([r['motion_id'] for r in examples]))
        parity=[]
        if job['sampling_seed']==SAMPLES[0]:
            base=ROOT/'outputs/itm_rework/method/publication_head_reference_ablation_authorized_20261014_v1'/str(job['training_seed'] or SEEDS[0])/'artifacts'/arm/('preview-0800' if arm=='MDM' else 'preview-8000')
            for mid in ('001539','002137','014437','012696'):
                old=base/(mid+'.npz')
                # Historical baseline was written at update0, not selected from previews.
                if arm=='MDM' and not old.exists():
                    matches=list((base.parent).glob('preview-*'+'/'+mid+'.npz'))
                    if len(matches)!=1:raise ValueError('Unique historical MDM reference required')
                    old=matches[0]
                with np.load(old) as a,np.load(output/(mid+'.npz')) as b:
                    error=float(np.max(np.abs(a['normalized_humanml263'].astype(np.float64)-b['normalized_humanml263'].astype(np.float64))))
                parity.append(dict(motion_id=mid,reference=artifact(old),max_feature_error=error))
                if error>2e-5:raise ValueError('Historical fixed-noise sampling parity failed')
        assert guard.state['samples']==guard.state['decodes']==157 and guard.state['mdm_calls']==157000
        assert guard.state['encoder_calls']==(0 if arm=='MDM' else 157*(2 if arm=='delta' else 1))
        assert guard.state['caption_batches']==23 and guard.state['caption_examples']==1437 and guard.state['semantic_batches']==10
        result=dict(**job,metrics=metrics,rows=rows,embeddings=artifact(output/'embeddings.npz'),case_directory=str(public.relative_to(Path(plan['analysis_directory']))),
            parity=parity,subgroups={})
        for name,key,threshold in [('low_acceleration','acceleration_RMS_m_s2',plan['subgroups']['low_acceleration_threshold_m_s2']),
                ('low_orientation','orientation_RMS_from_initial_deg',plan['subgroups']['low_orientation_threshold_deg'])]:
            selected=[row['metrics'] for row,r in zip(rows,examples) if r[key]<=threshold]
            result['subgroups'][name]=dict(sources=len(selected),metrics=metric_mean(selected))
        write(output/'pass.json',result);write(Path(plan['analysis_directory'])/'passes'/(job['id']+'.json'),result)
        guard.state.update(status='completed',phase='completed');guard.publish()
    except BaseException as error:
        guard.state.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)));guard.publish();raise


def publish_pass(plan,job,run,start):
    root=Path(plan['analysis_directory']);live=read(root/'live.json');result=read(run/job['id']/'artifacts/pass.json')
    compact={k:result[k] for k in ('id','arm','training_seed','sampling_seed','metrics','case_directory','subgroups')}
    live['passes'].append(compact);live['summary']=seed_aggregate(live['passes']);live['elapsed_seconds']=time.monotonic()-start
    write(root/'live.json',live)


def complete_audit(plan_path,run):
    plan=read(plan_path);root=Path(plan['analysis_directory']);passes=[];noise={};replays=0
    dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])) for k in ('motion_mean','motion_std')]
    inputs={}
    for r in plan['examples']:
        with np.load(verify(r['input'])) as z:inputs[r['motion_id']]=(z['gt'].copy(),np.rint((z['motion']*std+mean)[:,-4:]).astype(bool))
    for job in plan['jobs']:
        result=read(run/job['id']/'artifacts/pass.json');passes.append(result)
        assert len(result['rows'])==157 and [r['motion_id'] for r in result['rows']]==[r['motion_id'] for r in plan['examples']]
        for row in result['rows']:
            key=(job['sampling_seed'],row['motion_id']);noise_id=row['random_plans'][0]['random_plan_id']
            if key in noise:assert noise[key]==noise_id
            else:noise[key]=noise_id
            with np.load(verify(row['source'])) as z:
                motion=z['motion'][0];assert motion.shape==(next(r['frames'] for r in plan['examples'] if r['motion_id']==row['motion_id']),22,3)
                assert z['frame_mask'].all() and np.isfinite(z['normalized_humanml263']).all()
            gt,contact=inputs[row['motion_id']]
            metrics=evaluate_motion(motion,gt,'head');metrics.update(evaluate_sensor_relative(motion,gt,'head'));metrics.update(quality_proxy(motion,contact))
            for key,value in metrics.items():
                if key not in row['metrics']:continue
                if value is None:assert row['metrics'][key] is None
                elif isinstance(value,(float,int)):
                    assert np.isclose(value,row['metrics'][key],atol=1e-10,rtol=1e-10);replays+=1
        with np.load(verify(result['embeddings'])) as z:
            score,ranks=retrieval_scores(z['text'],z['generated'],plan['retrieval']['groups'])
            np.testing.assert_allclose(score,[r['metrics']['matching_score'] for r in result['rows']],atol=1e-12,rtol=1e-12)
            assert fid_low_rank(z['GT'],z['generated'])==result['metrics']['FID_fullbody']['mean']
    states=[read(run/j['id']/'worker_status.json') for j in plan['jobs']]
    counts={key:sum(s[key] for s in states) for key in ('samples','mdm_calls','encoder_calls','caption_batches','caption_examples','semantic_batches','decodes')}
    for key in counts:
        if key in plan['budget']:assert counts[key]==plan['budget'][key]
    assert len(noise)==471
    write(root/'audit.json',dict(status='passed',plan=artifact(plan_path),counts=counts,unique_sources=157,paired_noise_groups=471,
        control_quality_scalar_replays=replays,training_updates=0,first_repeat_historical_parity=[p['parity'] for p in passes if p['parity']],
        conditional_multimodality=None,formal_test=False))
    with (root/'per_source.csv').open('w') as stream:
        keys=sorted(passes[0]['rows'][0]['metrics']);writer=csv.DictWriter(stream,fieldnames=['arm','training_seed','sampling_seed','motion_id']+keys);writer.writeheader()
        for p in passes:
            for r in p['rows']:writer.writerow(dict(arm=p['arm'],training_seed=p['training_seed'],sampling_seed=p['sampling_seed'],motion_id=r['motion_id'],**r['metrics']))
    summary=seed_aggregate(passes);write(root/'summary.json',dict(status='completed',summary=summary,
        subgroups={name:seed_aggregate([dict(arm=p['arm'],training_seed=p['training_seed'],metrics=p['subgroups'][name]['metrics']) for p in passes])
            for name in ('low_acceleration','low_orientation')},scientific_limits=plan['scientific_limits']))
    columns=['observed_relative_position_mean_m','head_or_wrists_position_joint_proxy_m','observed_relative_velocity_RMSE_m_s','root_path_RMSE_m',
        'matching_score','R_precision_top1_32candidate','FID_fullbody','Diversity_150pairs','observed_relative_jerk_mean_m_s3','GT_contact_horizontal_speed_proxy_m_s']
    report=['# 完整157val单头编码对照','', '使用8000更新最终权重，三训练种子、三采样重复；MDM仅三个采样重复。未新增训练。',
        '', '| 方法 | '+' | '.join(columns)+' |','| --- | '+' | '.join(['---']*len(columns))+' |']
    for arm in ('MDM','absolute','delta'):
        report.append('| '+arm+' | '+' | '.join(f"{summary[arm][k]['mean']:.6f}" if summary[arm][k]['mean'] is not None else '未计算' for k in columns)+' |')
    report+=['','每模型先平均157来源，再平均3采样重复，最后报告3训练种子均值与标准差；详见summary.json。所有指标有效分母与缺失值保存在pass/逐来源文件。',
        '', 'R-precision采用固定32候选，末组29真实查询补3候选而不纳入补充查询。FID使用全部157全身动作，协方差秩至多156。',
        '', *plan['scientific_limits'], '', plan['retention_decision']['completion_message']]
    (root/'report.md').write_text('\n'.join(report)+'\n')
    decision=dict(plan['retention_decision'],status='awaiting_user_decision',result=artifact(root/'summary.json'),audit=artifact(root/'audit.json'),
        checkpoint_files_preserved=True,automatic_method_change=False,completed_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write(root/'decision_pending.json',decision)
    live=read(root/'live.json');live.update(status='completed',summary=summary,decision=decision,completed_samples=3297,
        report='report.md',audit='audit.json',per_source='per_source.csv',completion_message=decision['completion_message'])
    write(root/'live.json',live)


def execute(plan_path,run):
    if run.exists():raise FileExistsError(run)
    plan=read(plan_path)
    for a in plan['expected_artifacts']:verify(a)
    if not read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']:raise ValueError('Standing GPU authorization required')
    run.mkdir(parents=True);start=time.monotonic();deadline=start+plan['budget']['absolute_seconds'];completed=[];uuid=plan['preferred_gpu_uuid']
    write(run/'queue_status.json',dict(status='running',plan=artifact(plan_path),completed_jobs=[],budget=plan['budget']))
    live=read(Path(plan['analysis_directory'])/'live.json');live['status']='running';write(Path(plan['analysis_directory'])/'live.json',live)
    try:
        with (Path('/tmp')/('itm-b0-'+uuid+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            for job in plan['jobs']:
                directory=run/job['id'];directory.mkdir()
                context=dict(plan=artifact(plan_path),job=job,gpu_uuid=uuid,previous_samples=len(completed)*157,
                    deadline_monotonic=min(deadline,time.monotonic()+plan['budget']['per_job_seconds']),status_path=str(directory/'worker_status.json'),
                    authorization='user_approved_full_comparison_and_completion_reminder_20261014')
                write(directory/'execution.json',context)
                def check():
                    if time.monotonic()>=context['deadline_monotonic']:raise TimeoutError('Parent job deadline')
                preflight_gpu(uuid,evidence_dir=directory/'preflight',check=check)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
                command=[sys.executable,str(Path(__file__).resolve()),'worker','--plan',str(plan_path),'--context',str(directory/'execution.json'),'--output',str(directory/'artifacts')]
                with (directory/'worker.log').open('x') as log:
                    child=subprocess.Popen(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    write(directory/'process.json',dict(pid=child.pid,command=command))
                    try:code=child.wait(timeout=max(.01,context['deadline_monotonic']-time.monotonic()))
                    except BaseException:child.kill();child.wait();raise
                state=read(directory/'worker_status.json')
                if code or state['status']!='completed':raise RuntimeError(f'Full worker failed: {job["id"]}: {code}')
                completed.append(dict(job=job['id'],status=artifact(directory/'worker_status.json')));publish_pass(plan,job,run,start)
                write(run/'queue_status.json',dict(status='running',plan=artifact(plan_path),completed_jobs=completed,elapsed_seconds=time.monotonic()-start,budget=plan['budget']))
            complete_audit(plan_path,run)
            write(run/'queue_status.json',dict(status='completed',plan=artifact(plan_path),completed_jobs=completed,elapsed_seconds=time.monotonic()-start,budget=plan['budget']))
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error))
        write(run/'queue_status.json',dict(status='failed',completed_jobs=completed,elapsed_seconds=time.monotonic()-start,failure=failure))
        path=Path(plan['analysis_directory'])/'live.json';live=read(path);live.update(status='failed',failure=failure);write(path,live);raise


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
