#!/usr/bin/env python3
"""Frozen512 test-source comparison, in four bounded append-only stages.

Annotation review remains pending: outputs are provisional, never certified test.
"""
import argparse
from collections import defaultdict
import csv
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from itm.data.caption_time import parse_timed_caption
from itm.metrics.humanml_semantics import text_tokens
from itm.models.mdm_correction import ROOT, artifact, verify, read, array_sha, encode_control
from itm.models.mdm_imu_control import make_text_imu_guidance_model
from itm.models.mdm_sampling import sample_addressed_ddpm
from run_expanded_canonical_training import write
from run_mdm_correction_worker import batch_inputs
from run_publication_multimodality import load_architecture
from run_publication_injection_full_v2 import FullGuard, co_embeddings
from run_publication_robustness import load_item, augment_retrieval
from publication_robustness import motion_metrics
from publication_head_full_metrics import retrieval_groups, retrieval_scores, fid_low_rank
from publication_multimodality_metrics import bootstrap_means
from evaluate_head_semantics import load_evaluator
from itm_contended_gpu_preflight import preflight_gpu

PROTOCOL=ROOT/'docs/itm_rework/protocol/publication_test_main_20261021_v1'
ANALYSIS=ROOT/'outputs/itm_rework/analysis/publication-test-main-20261021-v1'
RUN=ROOT/'outputs/itm_rework/method/publication_test_main_authorized_20261021_v1'
DELIVERY=ROOT/'outputs/itm_rework/protocol/publication_test_main_20261021_v1'
DATA=ROOT/'outputs/itm_rework/data/publication_test_inputs_20261021_v1/dataset.json'
PRIOR=ROOT/'docs/itm_rework/protocol/publication_robustness_recovery_20261021_v5/plan.json'
SEEDS=[20261012,20261013,20261014]; SAMPLES=[20261112,20261113,20261114]
ARMS=['MDM','absolute','controlnet']


def compact(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n');tmp.replace(path)


def zipped(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('xb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as stream:
            stream.write(json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())
    tmp.replace(path)


def result(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:return json.load(stream)


def pid_for(arm,seed,sample):return f'{arm}-{seed or 0}-{sample}'


def make_jobs(models,groups):
    jobs=[]
    for stage in [1,2,3,4]:
        sample=SAMPLES[0] if stage<=2 else SAMPLES[stage-2]
        chosen=[m for m in models if (stage==1 and m['training_seed'] in [None,SEEDS[0]]) or
                (stage==2 and m['arm']!='MDM' and m['training_seed'] in SEEDS[1:]) or stage>=3]
        for gi,group in enumerate(groups):
            for m in chosen:
                population=pid_for(m['arm'],m['training_seed'],sample)
                jobs.append(dict(m,sampling_seed=sample,stage=stage,group=gi,population=population,
                    id=population+f'--group{gi:02}',indices=group['candidates']))
    return jobs


class CPUCounter:
    def __init__(self):self.state=dict(semantic_batches=0)
    def check(self):pass


def prepare():
    if any(p.exists() for p in [PROTOCOL,ANALYSIS,RUN,DELIVERY]):raise FileExistsError('Fresh test experiment required')
    old=read(PRIOR);dataset=read(DATA);dev=read(verify(dataset['normalization_reference']))
    assert dataset['data_counts']==dict(test=512) and not dataset['formal_evaluation_admissible']
    assert dataset['normalization']==dev['normalization']
    records=sorted(dataset['records'],key=lambda r:r['motion_id'])
    assert len(records)==len({r['source_group_id'] for r in records})==512
    assert not {r['source_group_id'] for r in records}&{r['source_group_id'] for r in dev['records']}
    delivery=ROOT/'outputs/itm_rework/analysis/publication-robustness-recovery-20261021-v5/completion_delivery.json'
    assert read(delivery)['status']=='passed'
    groups=retrieval_groups(512);models=[dict(old['models'][0],arm='MDM',training_seed=None)]+old['models']
    assert len(models)==7 and models[0]['checkpoint']==next(m['checkpoint'] for m in models if m['arm']=='absolute' and m['training_seed']==SEEDS[0])
    jobs=make_jobs(models,groups)
    assert len(jobs)==336 and [sum(j['stage']==s for j in jobs) for s in [1,2,3,4]]==[48,64,112,112]
    dependencies=[artifact(Path(__file__)),artifact(DATA),artifact(PRIOR),artifact(delivery),dataset['verification'],dataset['plan'],dataset['normalization_reference']]
    dependencies+=old['expected_artifacts']+list(old['semantic_assets'].values())+[old['common']['backbone']]+[m['checkpoint'] for m in models]
    dependencies += [artifact(ROOT/p) for p in ['scripts/run_publication_multimodality.py','scripts/run_publication_injection_full_v2.py',
        'scripts/run_publication_robustness.py','scripts/publication_robustness.py','scripts/publication_head_full_metrics.py',
        'scripts/mdm_ric_only_runtime.py','scripts/run_mdm_correction_worker.py','src/itm/models/mdm_sampling.py',
        'src/itm/models/mdm_imu_control.py','src/itm/models/mdm_controlnet_baseline.py','src/itm/metrics/humanml_semantics.py',
        'src/itm/demo/static/test-main-review.html','src/itm/demo/static/test-main-review.js','src/itm/demo/static/review-geometry.js',
        'scripts/check_publication_test_main_frontend.cjs','tests/test_publication_test_main.py','docs/itm_rework/protocol/ACTIVE_HEAD_METHOD_20261015.json']]
    for a in dependencies:verify(a)
    PROTOCOL.mkdir(parents=True);ANALYSIS.mkdir(parents=True);DELIVERY.mkdir(parents=True)
    write(PROTOCOL/'test_exposure.json',dict(scope='GT/caption/reference preparation before frozen-model inference',
        prior_processing_known=True,MDM_pretraining_unseen_certified=False,selection_changed=False,
        manual_semantic_admission=False,model_generations=0,training_updates=0,dataset=artifact(DATA)))
    from clip.clip import _tokenizer
    examples=[]
    for record in records:
        mid=record['motion_id'];item=load_item(dict(record,caption=record['text']))
        captions=[a for a in record['source_pair_artifacts'] if a['path'].endswith('/caption.txt')];assert len(captions)==1
        cp=verify(captions[0]);c=parse_timed_caption([x for x in cp.read_text().splitlines() if x.strip()][record['caption_index']])
        assert c.text==record['text'] and c.start==c.end==0
        tokens,length,original=text_tokens(c.tokens)
        assert 40<=record['frames']<=196 and item['motion'].shape==(record['frames'],263)
        np.testing.assert_array_equal(item['timestamps'],(np.arange(record['frames'])/20).astype(np.float32))
        row=dict(motion_id=mid,frames=record['frames'],caption=c.text,tokens=tokens,caption_length=length,
            original_token_count=original,input=record['input'],source_group_id=record['source_group_id'],caption_source=captions[0],
            semantic_review=record['semantic_review'],formal_test_admitted=False,
            CLIP_content_tokens=len(_tokenizer.encode(c.text)),CLIP_truncated=len(_tokenizer.encode(c.text))>20)
        examples.append(row)
        compact(ANALYSIS/'GT'/(mid+'.json'),dict(**row,motion=item['gt'].tolist(),timestamps=item['timestamps'].tolist(),fps=20))
        compact(ANALYSIS/'signals/clean'/(mid+'.json'),dict(raw_head_acceleration=item['acceleration'][:,4].tolist(),
            head_orientation=item['orientation'][:,4].tolist(),valid_frames=[True]*record['frames']))
    # Freeze GT/text embeddings by the exact same32-source evaluator batches used later by every model.
    plan=dict(version='publication-test-main-20261021-v1',dataset=artifact(DATA),normalization_reference=dataset['normalization_reference'],
        common=old['common'],semantic_assets=old['semantic_assets'],mdm_root=old['mdm_root'],models=models,examples=examples,
        jobs=jobs,retrieval_groups=groups,training_seeds=SEEDS,sampling_seeds=SAMPLES,sampling=old['sampling'],
        preferred_gpu_uuid=old['preferred_gpu_uuid'],analysis_directory=str(ANALYSIS),expected_artifacts=dependencies,
        budget=dict(samples=10752,jobs=336,stage_jobs=[48,64,112,112],stage_samples=[1536,2048,3584,3584],
            stage_seconds=[28800,32400,43200,43200],per_job_seconds=900,memory_bytes=8*1024**3,
            minimum_free_bytes=8*1024**3,per_job_output_bound_bytes=64*1024**2,delivery_reserve_bytes=1024**3,
            first_failure_stop=True,automatic_failure_retry=False,training_updates=0),
        formal_test_admitted=False,manual_semantic_admission=False,test_use_policy='Frozen-checkpoint provisional evaluation; annotation review pending, no test-guided model/parameter/case selection.',
        scientific_limits=[
            '512 complete original-test sources, source/physical-file isolated from1280train/157val, selected before model generation. Native time/FK/input verification inherited; no cache rebuild or normalization fit.',
            'Test annotations remain pending explicit semantic review; all outputs/metrics provisional. No conversion to certified test, cross-subject, or MDM-pretraining-unseen claims.',
            'MDM Text-only and absolute main method and same-MDM ControlNet-style baseline. Fixed existing8000-update checkpoints,3 training seeds for controllers and3 sampling repeats; MDM has3 draws and no training-seed duplication.',
            'Four append-only bounded stages:1536/2048/3584/3584 outputs. Stage1 is one trained seed and one sampling repeat, not the final3x3 result. No checkpoint/CFG/step/architecture tuning using test.',
            '16 fixed32-candidate retrieval groups frozen before inference; jobs align with groups. Recompute Matching/R@1/2/3 within these groups. FID/Diversity only for complete512-source populations, never partial32.',
            'GT/text evaluator embeddings frozen before inference, same group batches/normalizations for every model. Native CLIP HumanML context truncation inherited; displayed full captions need not be fully encoded.',
            '1000DDPM, CFG2.5/1/1, strictFP32, no padding, same source-addressed noise across models/train seeds. All test captions sorted byID in batches64 for CLIP caching; no val captions added.',
            'Only world acceleration/orientation, head-slot4, valid masks and real timestamps enter control. Generation uses zero motion placeholders; GT motion/positions/rotations never provided as inference conditions.',
            'Joint, contact/floor and jerk proxies retained. No generated sensor-mount closure or real-device certification; no jump-as-airborne-failure metric.',
            'Full random-draw provenance and embeddings retained in losslessly compressed pass files; public motion JSON is compact. No duplicated uncompressed pass copies. All samples retained, no best-of selection.'])
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'))
    mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    means=[mean,std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
    text=np.empty((512,512),np.float32);gt=np.empty_like(text);guard=CPUCounter()
    for group in groups:
        indices=group['candidates'];ex=[examples[i] for i in indices]
        features=[load_item(r)['motion'] for r in ex]
        a,b=co_embeddings(evaluator,vectorizer,ex,features,means,guard);text[indices]=a;gt[indices]=b
    assert guard.state['semantic_batches']==16
    np.savez_compressed(PROTOCOL/'semantic_reference.npz',ids=np.array([r['motion_id'] for r in examples]),text=text,gt=gt)
    plan['semantic_reference']=artifact(PROTOCOL/'semantic_reference.npz');plan['expected_artifacts'].append(plan['semantic_reference'])
    matching,ranks=retrieval_scores(text,gt,groups)
    write(PROTOCOL/'GT_semantic_audit.json',dict(status='numeric_reference_frozen',matching_mean=float(matching.mean()),
        R_precision_top1=float((ranks<=1).mean()),rows=[dict(motion_id=r['motion_id'],matching_score=float(matching[i]),rank=int(ranks[i]),semantic_review=r['semantic_review']) for i,r in enumerate(examples)],
        manual_semantic_admission=False,model_generations=0,source_selection_changed=False))
    plan['sampling']=dict(plan['sampling'],group='publication-head-test-{motion_id}',
        caption_cache='All512 test captions sorted by motion_id, chunks64,8 batches. Native HumanML CLIP truncation inherited.')
    write(PROTOCOL/'plan.json',plan)
    write(ANALYSIS/'live.json',dict(title='步骤23 · 512来源冻结模型对照（标注待审）',status='prepared',plan=artifact(PROTOCOL/'plan.json'),
        examples=examples,initial_source=examples[groups[0]['candidates'][0]]['motion_id'],first_group_ids=[examples[i]['motion_id'] for i in groups[0]['candidates']],training_seeds=SEEDS,sampling_seeds=SAMPLES,
        CLIP_truncated_sources=sum(r['CLIP_truncated'] for r in examples),
        summary={},population_metrics={},completed_samples=0,total_samples=10752,progress=None,notes=plan['scientific_limits'],stage=1))
    summarize(plan)
    print(dict(status='prepared',sources=512,total_samples=10752,stage1_samples=1536,stage1_jobs=48,GT_matching=float(matching.mean()),plan=artifact(PROTOCOL/'plan.json')),flush=True)


class Guard(FullGuard):
    def forward(self,module,args):
        self.state['mdm_calls']+=1
        if self.state['mdm_calls']>32000:raise RuntimeError('32-source job denoiser limit')


def worker(planpath,contextpath,output):
    plan,context=read(planpath),read(contextpath);guard=Guard(context,plan)
    try:
        assert artifact(planpath)==context['plan'] and os.environ['CUDA_VISIBLE_DEVICES']==context['gpu_uuid']
        for a in plan['expected_artifacts']:verify(a)
        torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats();torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        job=context['job'];torch.manual_seed(job['training_seed'] or SEEDS[0]);np.random.seed(job['sampling_seed'])
        dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
        model,diffusion,controlled,encoder,original,handles,backbone=load_architecture(plan,job,mean,std)
        model.register_forward_pre_hook(guard.forward);encoder.register_forward_pre_hook(guard.encoder_forward)
        ex=[plan['examples'][i] for i in job['indices']];wanted={r['motion_id'] for r in ex};cache={}
        with torch.inference_mode():
            for start in range(0,512,64):
                records=sorted(dataset['records'],key=lambda r:r['motion_id'])[start:start+64];v=model.encode_text([r['text'] for r in records]);guard.ensure_finite(v,'CLIP')
                guard.state['caption_batches']+=1;guard.state['caption_examples']+=len(records)
                for i,r in enumerate(records):
                    if r['motion_id'] in wanted:cache[r['motion_id']]=v[:,i:i+1].clone()
        guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original);guided.eval()
        output.mkdir(parents=True,exist_ok=False);rows=[];features=[]
        for r in ex:
            item=load_item(r);item['sensor_mask']=np.array([False,False,False,False,True,False])
            _,y=batch_inputs([dict(item,motion=np.zeros((r['frames'],263),np.float32))],[dict(text_present=True,imu_present=job['arm']!='MDM')],'cuda:0')
            assert y['mask'].all() and y['lengths'].item()==r['frames'] and not {'gt','joints','local_rotation','canonical_local_rotation'}&set(y)
            np.testing.assert_array_equal(y['imu_timestamps'].cpu().numpy()[0],item['timestamps'])
            if job['arm']=='MDM':y['imu_control']=torch.zeros((1,r['frames'],512),device='cuda:0')
            else:
                with torch.inference_mode():y['imu_control'],y['imu_condition_present']=encode_control(encoder,y,mode='none')
            y.update(text_embed=cache[r['motion_id']],imu_control_mode='none',text_scale=2.5,imu_scale=1.,joint_scale=1.,
                backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'));y.pop('imu_reference')
            value,random=sample_addressed_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-test-'+r['motion_id']],
                sample_seed=job['sampling_seed'],backbone_id=plan['common']['backbone']['sha256'],run_guard=guard)
            motion=backbone.decode_motion(value)[0].cpu().numpy();guard.ensure_finite(value,'Motion features')
            path=output/(r['motion_id']+'.npz');np.savez_compressed(path,normalized_humanml263=value.cpu().numpy(),motion=motion[None],frame_mask=np.ones((1,r['frames']),bool))
            row=dict(arm=job['arm'],training_seed=job['training_seed'],sampling_seed=job['sampling_seed'],motion_id=r['motion_id'],
                source=artifact(path),input=r['input'],checkpoint=job['checkpoint'],random_plans=random,text_embedding_sha256=array_sha(cache[r['motion_id']]),
                metrics=motion_metrics(motion,item,mean,std),formal_test_admitted=False)
            rows.append(row);features.append(value[0,:,0].T.cpu().numpy())
            compact(ANALYSIS/'cases'/job['population']/(r['motion_id']+'.json'),dict(motion=motion.tolist(),metrics=row['metrics'],
                provenance=dict(source=row['source'],checkpoint=job['checkpoint'],input=r['input'],random_plan_id=random[0]['random_plan_id']),formal_test_admitted=False))
            guard.state.update(phase='sampling',active_case=r['motion_id']);guard.state['samples']+=1;guard.state['decodes']+=1;guard.publish()
        evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'))
        means=[mean,std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
        text,embedding=co_embeddings(evaluator,vectorizer,ex,features,means,guard)
        with np.load(verify(plan['semantic_reference'])) as ref:np.testing.assert_allclose(text,ref['text'][job['indices']],atol=2e-5,rtol=0)
        augment_retrieval(rows,text,embedding,[dict(candidates=list(range(32)),query_count=32)])
        for row in rows:
            path=ANALYSIS/'cases'/job['population']/(row['motion_id']+'.json');page=read(path);page['metrics']=row['metrics'];compact(path,page)
        assert guard.state['samples']==guard.state['decodes']==32 and guard.state['mdm_calls']==32000
        assert guard.state['caption_batches']==8 and guard.state['caption_examples']==512 and guard.state['semantic_batches']==1
        assert guard.state['encoder_calls']==(0 if job['arm']=='MDM' else 32) and model.rot2xyz.calls==0
        np.savez_compressed(output/'embeddings.npz',ids=np.array([r['motion_id'] for r in rows]),text=text,motion=embedding)
        passed=dict(**job,rows=rows,SMPL_calls=0);zipped(output/'pass.json.gz',passed)
        public=ANALYSIS/'passes'/(job['id']+'.json.gz');public.parent.mkdir(exist_ok=True);os.link(output/'pass.json.gz',public)
        slim=[dict({k:v for k,v in r.items() if k not in ['random_plans','text_embedding','motion_embedding']},random_plan_id=r['random_plans'][0]['random_plan_id']) for r in rows]
        compact(ANALYSIS/'rows'/(job['id']+'.json'),dict(**job,rows=slim,archive=artifact(output/'pass.json.gz'),embeddings=artifact(output/'embeddings.npz')))
        guard.state.update(status='completed',phase='completed');guard.publish()
    except BaseException as e:
        guard.state.update(status='failed',failure=dict(type=type(e).__name__,message=str(e)));guard.publish();raise


def passes():return [result(p) for p in sorted((ANALYSIS/'passes').glob('*.json.gz'))]


def slim_passes():return [read(p) for p in sorted((ANALYSIS/'rows').glob('*.json'))]


def summarize(plan):
    data=slim_passes();rows=[r for p in data for r in p['rows']];summary={}
    metric_path=ANALYSIS/'population_metrics.json'
    populations=read(metric_path)['populations'] if metric_path.exists() else {}
    for arm in ARMS:
        selected=[r for r in rows if r['arm']==arm]
        if not selected:continue
        metrics={}
        for k in sorted(selected[0]['metrics']):
            finite=[r for r in selected if isinstance(r['metrics'][k],(int,float))]
            seed_means=[np.mean([r['metrics'][k] for r in finite if r['training_seed']==s]) for s in {r['training_seed'] for r in finite}]
            metrics[k]=dict(mean=float(np.mean(seed_means)) if seed_means else None,training_seed_std=float(np.std(seed_means,ddof=1)) if len(seed_means)>1 else None,
                valid_sources=len({r['motion_id'] for r in finite}),total_sources=512)
        summary[arm]=dict(clean=dict(metrics=metrics,samples=len(selected),sources=len({r['motion_id'] for r in selected})))
    grouped=defaultdict(list)
    for p in data:grouped[p['population']].append(p)
    with np.load(verify(plan['semantic_reference'])) as ref:gt=ref['gt'].copy()
    ids=[r['motion_id'] for r in plan['examples']]
    rng=np.random.RandomState(20261213);a,b=[rng.choice(512,300,replace=False) for _ in range(2)]
    for population,pp in grouped.items():
        if population in populations or sum(len(p['rows']) for p in pp)!=512:continue
        by_id={}
        for p in pp:
            with np.load(verify(p['embeddings'])) as z:
                by_id.update({mid:v for mid,v in zip(z['ids'].tolist(),z['motion'])})
        assert len(by_id)==512
        emb=np.array([by_id[mid] for mid in ids])
        populations[population]=dict(FID_512=fid_low_rank(gt,emb),Diversity_300=float(np.linalg.norm(emb[a]-emb[b],axis=-1).mean()),sources=512)
    write(ANALYSIS/'population_metrics.json',dict(status='partial',populations=populations,scope='Only complete512-source populations. No FID for partial32-source groups.'))
    if rows:
        with (ANALYSIS/'per_sample.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            fields=['arm','training_seed','sampling_seed','motion_id']+sorted(rows[0]['metrics'])
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for row in rows:writer.writerow({**{k:row[k] for k in fields[:4]},**row['metrics']})
    live=read(ANALYSIS/'live.json');live.update(summary=summary,population_metrics=populations,completed_passes=len(data));write(ANALYSIS/'live.json',live)


def audit(plan,selected_jobs):
    available={p['id']:p for p in slim_passes()};dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    inputs={r['motion_id']:load_item(r) for r in plan['examples']};scalar=0
    for job in selected_jobs:
        entry=available[job['id']];p=result(verify(entry['archive']));assert len(p['rows'])==32
        text=np.array([r['text_embedding'] for r in p['rows']]);emb=np.array([r['motion_embedding'] for r in p['rows']])
        matching,rank=retrieval_scores(text,emb,[dict(candidates=list(range(32)),query_count=32)])
        for i,r in enumerate(p['rows']):
            with np.load(verify(r['source'])) as z:motion=z['motion'][0];assert z['frame_mask'].all()
            for k,v in motion_metrics(motion,inputs[r['motion_id']],mean,std).items():
                if v is None:assert r['metrics'][k] is None
                else:assert np.isclose(v,r['metrics'][k],atol=1e-10,rtol=1e-10);scalar+=1
            assert np.isclose(matching[i],r['metrics']['matching_score'],atol=1e-10,rtol=1e-10)
            assert rank[i]==r['metrics']['retrieval_rank_32candidate']
            page=read(ANALYSIS/'cases'/p['population']/(r['motion_id']+'.json'));np.testing.assert_array_equal(page['motion'],motion.astype(float));assert page['metrics']==r['metrics']
    return dict(status='passed',jobs=len(selected_jobs),samples=32*len(selected_jobs),scalar_replays=scalar,formal_test_admitted=False)


def browser(destination,stage,first=False):
    destination.parent.mkdir(parents=True,exist_ok=True)
    command=['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_test_main_frontend.cjs'),str(destination),'--stage',str(stage)]
    if first:command.append('--first')
    with destination.with_suffix('.log').open('x') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)
    return artifact(destination/'browser_check.json')


def finalize(plan):
    data=slim_passes();rows=[r for p in data for r in p['rows']]
    assert len(data)==336 and len(rows)==10752 and {p['id'] for p in data}=={j['id'] for j in plan['jobs']}
    prior=[]
    for stage in [1,2,3,4]:
        delivery=read(ANALYSIS/f'stage{stage}_delivery.json');assert delivery['status']=='passed'
        checked=read(verify(delivery['numeric']));assert checked['samples']==plan['budget']['stage_samples'][stage-1]
        prior.append(delivery['numeric'])
    noise={};by_source=defaultdict(lambda:defaultdict(list))
    for r in rows:
        key=(r['motion_id'],r['sampling_seed'])
        if key in noise:assert noise[key]==r['random_plan_id']
        noise[key]=r['random_plan_id'];by_source[r['motion_id']][r['arm']].append(r)
    assert len(noise)==1536 and len(by_source)==512
    effects={};keys=['observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s',
        'head_or_wrists_position_joint_proxy_m','root_relative_MPJPE_m','root_path_RMSE_m','matching_score',
        'R_precision_top1_32candidate','jerk_absolute_m_s3','floor_penetration_mean_proxy_m']
    for first,second in [('absolute','MDM'),('controlnet','MDM'),('controlnet','absolute')]:
        effects[first+'-minus-'+second]={}
        for k in keys:
            delta=[]
            for mid,groups in sorted(by_source.items()):
                assert len(groups['MDM'])==3 and len(groups['absolute'])==len(groups['controlnet'])==9
                delta.append(float(np.mean([r['metrics'][k] for r in groups[first]])-np.mean([r['metrics'][k] for r in groups[second]])))
            effects[first+'-minus-'+second][k]=dict(mean_difference=float(np.mean(delta)),source_bootstrap95CI=bootstrap_means(delta,seed=20261021),sources=512)
    assert len(read(ANALYSIS/'population_metrics.json')['populations'])==21
    write(ANALYSIS/'paired_source_effects.json',dict(status='passed',effects=effects,source_resamples=2000,formal_test_admitted=False))
    write(ANALYSIS/'audit.json',dict(status='passed',stage_audits=prior,rows=10752,populations=21,sources=512,noise_groups=1536,
        scalar_replays=sum(read(verify(a))['scalar_replays'] for a in prior),formal_test_admitted=False))
    write(ANALYSIS/'completion_delivery.json',dict(status='passed',numeric=artifact(ANALYSIS/'audit.json'),
        paired_source_effects=artifact(ANALYSIS/'paired_source_effects.json'),annotation_review='pending',formal_test_admitted=False))


def execute(stage):
    planpath=PROTOCOL/'plan.json';plan=read(planpath);target_root=RUN/f'stage{stage}'
    if target_root.exists():raise FileExistsError('No automatic stage retry')
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    if stage>1:assert read(RUN/f'stage{stage-1}'/'queue_status.json')['status']=='completed'
    for a in plan['expected_artifacts']:verify(a)
    jobs=[j for j in plan['jobs'] if j['stage']==stage];target_root.mkdir(parents=True);start=time.monotonic();deadline=start+plan['budget']['stage_seconds'][stage-1]
    completed=[];previous=32*len(slim_passes())
    def publish(status,**extra):write(target_root/'queue_status.json',dict(status=status,stage=stage,completed_jobs=completed,stage_samples=32*len(completed),
        completed_samples=previous+32*len(completed),total_samples=10752,elapsed_seconds=time.monotonic()-start,**extra))
    try:
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            live=read(ANALYSIS/'live.json');live.update(status='running',stage=stage,progress=None);write(ANALYSIS/'live.json',live);publish('running')
            for job in jobs:
                free=shutil.disk_usage(ROOT).free;required=plan['budget']['minimum_free_bytes']+(len(jobs)-len(completed))*plan['budget']['per_job_output_bound_bytes']+plan['budget']['delivery_reserve_bytes']
                if free<required:raise OSError(f'Storage budget: {free} < {required}')
                target=target_root/job['id'];target.mkdir();context=dict(plan=artifact(planpath),job=job,gpu_uuid=plan['preferred_gpu_uuid'],
                    previous_samples=previous+32*len(completed),status_path=str(target/'worker_status.json'),deadline_monotonic=min(deadline,time.monotonic()+900))
                write(target/'execution.json',context)
                def check():
                    if time.monotonic()>=context['deadline_monotonic']:raise TimeoutError('Stage deadline')
                preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=target/'preflight',check=check)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
                command=[sys.executable,str(Path(__file__).resolve()),'worker','--context',str(target/'execution.json'),'--output',str(target/'artifacts')]
                with (target/'worker.log').open('x') as log:
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT);write(target/'process.json',dict(pid=child.pid,command=command))
                    try:code=child.wait(timeout=max(.01,context['deadline_monotonic']-time.monotonic()))
                    except BaseException:child.kill();child.wait();raise
                assert code==0 and read(target/'worker_status.json')['status']=='completed',f'Worker failed:{job["id"]}'
                case=ANALYSIS/'cases'/job['population'];mids={plan['examples'][i]['motion_id'] for i in job['indices']}
                size=sum(p.stat().st_blocks*512 for p in target.rglob('*') if p.is_file())+sum((case/(mid+'.json')).stat().st_blocks*512 for mid in mids)
                assert size<=plan['budget']['per_job_output_bound_bytes'],'Per-group disk allocation exceeded'
                completed.append(job['id']);summarize(plan);publish('running')
                if len(completed)==3 and stage==1:
                    check_result=audit(plan,jobs[:3]);write(ANALYSIS/'first_numeric.json',check_result)
                    receipt=browser(DELIVERY/'first-browser',stage,True)
                    write(ANALYSIS/'first_delivery.json',dict(status='passed',numeric=artifact(ANALYSIS/'first_numeric.json'),browser=receipt,formal_test_admitted=False))
            check_result=audit(plan,jobs);write(ANALYSIS/f'stage{stage}_audit.json',check_result)
            receipt=browser(DELIVERY/f'stage{stage}-browser',stage)
            write(ANALYSIS/f'stage{stage}_delivery.json',dict(status='passed',numeric=artifact(ANALYSIS/f'stage{stage}_audit.json'),browser=receipt,formal_test_admitted=False))
            if stage==4:finalize(plan)
            live=read(ANALYSIS/'live.json');live.update(status='stage_completed' if stage<4 else 'completed',progress=None);write(ANALYSIS/'live.json',live);publish('completed')
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));publish('failed',failure=failure)
        live=read(ANALYSIS/'live.json');live.update(status='failed',progress=None,failure=failure);write(ANALYSIS/'live.json',live);raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','execute','worker']);p.add_argument('--stage',type=int,choices=[1,2,3,4],default=1)
    p.add_argument('--context',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='execute':execute(a.stage)
    else:worker(PROTOCOL/'plan.json',a.context.resolve(),a.output.resolve())
