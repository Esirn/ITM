#!/usr/bin/env python3
"""Bounded CUDA prediction plus CPU fixed-IMU caption intervention for already trained direct baselines."""
import argparse,itertools,json,sys,time,subprocess,os,fcntl
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,array_sha
from itm.models.publication_direct_baselines import make_direct_model
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from run_publication_test_direct_20261023 import model_inputs
from run_publication_robustness import load_item
from run_publication_injection_full_v2 import co_embeddings
from evaluate_head_semantics import load_evaluator
from publication_text_edit_metrics import edit_metrics,text_preference,edit_displacement
from publication_multimodality_metrics import bootstrap_means
from baseline_test_common_20261102 import unique_artifacts

PROTOCOL=ROOT/'docs/itm_rework/protocol/publication_direct_text_edits_20261102_v2'
RUN=ROOT/'outputs/itm_rework/method/publication_direct_text_edits_authorized_20261102_v2'
OUT=ROOT/'outputs/itm_rework/analysis/publication-direct-text-edits-20261102-v2'
DELIVERY=ROOT/'outputs/itm_rework/protocol/publication_direct_text_edits_20261102_v2'
HISTORY=ROOT/'outputs/itm_rework/analysis/publication-text-edits-20261020-v1'
EDIT=ROOT/'docs/itm_rework/protocol/publication_text_edits_20261020_v1/plan.json'
TRAIN=ROOT/'docs/itm_rework/protocol/publication_direct_formal_20261016_v1/plan.json'
OLD=ROOT/'outputs/itm_rework/method/publication_direct_formal_authorized_20261016_v1'
SEEDS=[20261012,20261013,20261014]
ARMS=['simple_text_imu','simple_imu_only']

def summarize(rows):
    result={}
    for arm in ARMS:
        result[arm]={}
        for variant in ['clap','wave','tpose']:
            group=[r for r in rows if r['arm']==arm and r['variant']==variant];metrics={}
            if not group:continue
            for key in sorted({k for r in group for k,v in r['metrics'].items() if isinstance(v,(int,float))}):
                seeds=sorted({r['training_seed'] for r in group})
                values=[np.mean([r['metrics'][key] for r in group if r['training_seed']==seed]) for seed in seeds]
                sources=[np.mean([r['metrics'][key] for r in group if r['motion_id']==mid]) for mid in sorted({r['motion_id'] for r in group})]
                metrics[key]=dict(mean=float(np.mean(values)),training_seed_std=float(np.std(values,ddof=1)) if len(values)>1 else None,source_bootstrap95CI=bootstrap_means(sources,seed=20261021))
            result[arm][variant]=dict(samples=len(group),sources=8,metrics=metrics)
    return result

def prepare():
    assert not any(p.exists() for p in [PROTOCOL,RUN,OUT,DELIVERY])
    edit,train=read(EDIT),read(TRAIN)
    assert read(HISTORY/'completion_delivery.json')['status']=='passed'
    models=[];deps=[artifact(p) for p in [Path(__file__),EDIT,TRAIN,HISTORY/'completion_delivery.json',HISTORY/'live.json',
        ROOT/'scripts/publication_text_edit_metrics.py',ROOT/'scripts/run_publication_test_direct_20261023.py',
        ROOT/'src/itm/models/publication_direct_baselines.py',ROOT/'scripts/baseline_test_common_20261102.py',
        ROOT/'scripts/run_publication_injection_full_v2.py',ROOT/'scripts/evaluate_head_semantics.py',
        ROOT/'src/itm/demo/static/direct-text-edits-20261102-v2.html',ROOT/'src/itm/demo/static/direct-text-edits-20261102-v2.js',
        ROOT/'scripts/check_direct_text_edits_20261102_v2.cjs',ROOT/'tests/test_direct_text_edits_20261102.py',ROOT/'outputs/itm_rework/protocol/direct_text_edit_device_diagnostic_20261102.json',ROOT/'outputs/itm_rework/protocol/direct_text_edit_activation_diagnostic_20261102.json']]
    olddata=read(verify(train['dataset']));records={r['motion_id']:r for r in olddata['records']}
    for arm in ARMS:
        for seed in SEEDS:
            cp=artifact(OLD/str(seed)/'artifacts/checkpoints'/arm/'8000.pt')
            originals={r['motion_id']:artifact(OLD/str(seed)/'artifacts/final'/arm/'8000'/(r['motion_id']+'.npz')) for r in edit['examples']}
            parity={mid:dict(input=records[mid]['input'],source=artifact(OLD/str(seed)/'artifacts/final'/arm/'8000'/(mid+'.npz'))) for mid in ['001539','002137','014437','012696']}
            models.append(dict(arm=arm,training_seed=seed,sampling_seed=0,id=f'{arm}-{seed}-0',checkpoint=cp,originals=originals,parity=parity))
            deps+=[cp]+list(originals.values())+[a for v in parity.values() for a in v.values()]
    deps += [train['text_cache'],train['dataset'],edit['text_embeddings']]+list(edit['semantic_assets'].values())
    deps += [r['input'] for r in edit['examples']]
    deps=unique_artifacts(deps)
    for a in deps:verify(a)
    for p in [PROTOCOL,OUT,DELIVERY]:p.mkdir(parents=True)
    notes=edit['scientific_limits']+[
        'Extension: directText+IMU three trained weights,72 caption-conditioned outputs;66 newCUDA predictions,6 exact-caption originals reused. No retraining.',
        'IMU-only24 unique existing predictions displayed under three captions as a negative control;72 display rows are not72 independent predictions.',
        'All direct models have one deterministic prediction per trained seed, no random draw. Generative references retain three draws. Cross-method counts differ.',
        'CUDA original-caption replay tolerance2e-5, independentCPU decode for features/joints; same frozen train normalization and native512D CLIP cache. Missing slots masked.',
        'Eight selected development sources; Matching and closed-three-caption preference are diagnostics, not populationFID, standardRprecision or human success.']
    plan=dict(version='publication-direct-text-edits-20261102-v2',edit_plan=artifact(EDIT),training_plan=artifact(TRAIN),
        examples=edit['examples'],prompts=edit['prompts'],models=models,expected_artifacts=deps,
        parity_atol=2e-5,device_uuid='GPU-d37bc466-7ddc-4a40-e1e6-952a58d89004',
        predecessor_failure=artifact(ROOT/'outputs/itm_rework/method/publication_direct_text_edits_authorized_20261102_v1/queue_status.json'),
        runtime_policy='Use original CUDA fused Transformer for predictions; CPU evaluator/metrics. CUDA fused GELU differs from CPU math in installedTorch2.5.1; no model or tolerance changes.',budget=dict(absolute_seconds=1200,cpu_threads=2,training_updates=0,new_predictions=66,
            first_failure_stop=True,automatic_failure_retry=False),human_semantics_passed=False)
    write(PROTOCOL/'plan.json',plan)
    old=read(HISTORY/'live.json')
    write(OUT/'live.json',dict(title='固定头部IMU文本编辑：生成方法与直接回归',status='prepared',plan=artifact(PROTOCOL/'plan.json'),
        examples=edit['examples'],prompts=edit['prompts'],models=edit['models']+models,training_seeds=SEEDS,sampling_seeds=edit['sampling_seeds'],
        total_samples=66,completed_samples=0,total_rows=144,completed_rows=0,notes=notes,summary=old['summary'],progress=None,
        summary_scope='8个固定开发来源；直接模型每训练种子一次确定性预测，生成参考每种子三次采样。IMU-only跨文本重复仅用于显示，不作为独立样本。'))
    print(json.dumps(dict(status='prepared',frozen_dependencies=len(deps),new_predictions=66)),flush=True)

def execute():
    assert not RUN.exists()
    plan=read(PROTOCOL/'plan.json')
    for a in plan['expected_artifacts']:verify(a)
    RUN.mkdir(parents=True);started=time.monotonic();torch.set_num_threads(2)
    status=dict(status='running',phase='loading',predictions=0,model_forwards=0,semantic_batches=0,display_rows=0,training_updates=0,cuda_used=True)
    def check():
        if time.monotonic()-started>plan['budget']['absolute_seconds']:raise TimeoutError('Bounded caption-edit experiment deadline')
        assert torch.cuda.max_memory_allocated()<2*1024**3
    def publish():
        check();status['elapsed_seconds']=time.monotonic()-started;write(RUN/'queue_status.json',status)
        live=read(OUT/'live.json');live.update(status=status['status'],progress=status.copy(),completed_samples=status['predictions'],completed_rows=status['display_rows']);write(OUT/'live.json',live)
    try:
        assert os.environ['CUDA_VISIBLE_DEVICES']==plan['device_uuid']
        assert torch.cuda.device_count()==1
        lock=(Path('/tmp')/('itm-b0-'+plan['device_uuid']+'.lock')).open('a')
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from itm_contended_gpu_preflight import preflight_gpu
        preflight_gpu(plan['device_uuid'],evidence_dir=RUN/'preflight')
        torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats()
        torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        edit,train=read(verify(plan['edit_plan'])),read(verify(plan['training_plan']))
        dataset=read(verify(train['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
        with np.load(verify(train['text_cache'])) as z:text=dict(zip(z['ids'].tolist(),z['text'].copy()))
        with np.load(verify(edit['text_embeddings'])) as z:prompt_emb=z['text'].copy()
        evaluator,vectorizer=load_evaluator(edit,torch.device('cpu'))
        from data_loaders.humanml.scripts.motion_process import recover_from_ric
        means=[mean,std]+[np.load(verify(edit['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
        norm=[torch.from_numpy(v) for v in [mean,std]]
        items={r['motion_id']:load_item(r) for r in plan['examples']}
        rows=[];parity=[];changes=[];numeric_replays=0
        guard=SimpleNamespace(state=status,check=check)
        for entry in plan['models']:
            status.update(phase='parity',active_model=entry['id']);publish()
            state=torch.load(verify(entry['checkpoint']),map_location='cpu',weights_only=True)
            assert state['updates']==8000 and state['arm']==entry['arm'] and state['seed']==entry['training_seed']
            assert state['plan']==plan['training_plan'] and state['dataset']==train['dataset']
            model=make_direct_model(entry['arm']=='simple_text_imu').cuda().eval();model.load_state_dict(state['model_state'],strict=True)
            def forward(item,caption):
                check();status['model_forwards']+=1
                with torch.inference_mode():
                    feature=model(*model_inputs(item,caption,'cuda:0'))[0].cpu()
                    motion=recover_from_ric((feature*norm[1]+norm[0])[None,None],22).view(-1,22,3)
                assert torch.isfinite(feature).all() and torch.isfinite(motion).all()
                return feature.numpy(),motion.numpy()
            for mid,p in entry['parity'].items():
                with np.load(verify(p['input'])) as z:item={k:z[k].copy() for k in ['imu','timestamps']}
                f,m=forward(item,text[mid])
                with np.load(verify(p['source'])) as z:
                    df=float(np.max(np.abs(f.T[None,:,None]-z['normalized_humanml263'])));dm=float(np.max(np.abs(m[None]-z['motion'])))
                    np.testing.assert_allclose(f.T[None,:,None],z['normalized_humanml263'],atol=plan['parity_atol'],rtol=0)
                    np.testing.assert_allclose(m[None],z['motion'],atol=plan['parity_atol'],rtol=0)
                if mid=='001539':
                    masked=dict(item,imu=item['imu'].copy());masked['imu'][:,[0,1,2,3,5]]=np.nan
                    np.testing.assert_array_equal(forward(masked,text[mid])[0],f)
                    if entry['arm']=='simple_imu_only':np.testing.assert_array_equal(forward(item,np.full(512,np.nan,np.float32))[0],f)
                parity.append(dict(model=entry['id'],motion_id=mid,feature_max_abs=df,motion_max_abs_m=dm))
            write(DELIVERY/'parity.json',dict(status='passed',rows=parity))
            status['phase']='caption_intervention';features={};motions={};newrows=[]
            for ex in plan['examples']:
                mid=ex['motion_id'];oldref=entry['originals'][mid]
                with np.load(verify(oldref)) as z:oldf=z['normalized_humanml263'][0,:,0].T.copy();oldm=z['motion'][0].copy()
                compact(OUT/'original'/entry['id']/(mid+'.json'),dict(motion=oldm.tolist(),metrics=edit_metrics(oldm,items[mid]['gt']),provenance=dict(source=oldref,original_caption=ex['caption'])))
                for prompt in plan['prompts']:
                    variant=prompt['variant'];reuse=entry['arm']=='simple_imu_only' or prompt['caption']==ex['caption']
                    if reuse:f,m=oldf,oldm;source=oldref
                    else:
                        f,m=forward(items[mid],text[prompt['original_motion_id']]);path=RUN/'predictions'/entry['id']/variant/(mid+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(path,normalized_humanml263=f.T[None,:,None],motion=m[None]);source=artifact(path);status['predictions']+=1
                    features[(mid,variant)]=f;motions[(mid,variant)]=m
                    newrows.append(dict(arm=entry['arm'],training_seed=entry['training_seed'],sampling_seed=0,motion_id=mid,variant=variant,
                        caption=prompt['caption'],source=source,input=ex['input'],checkpoint=entry['checkpoint'],reused_original=reuse,
                        text_embedding_sha256=array_sha(text[prompt['original_motion_id']]) if entry['arm']=='simple_text_imu' else None,
                        metrics=edit_metrics(m,items[mid]['gt']),deterministic=True))
                    status['display_rows']+=1
                for a,b in itertools.combinations(['clap','wave','tpose'],2):
                    d=edit_displacement(motions[(mid,a)],motions[(mid,b)])
                    if entry['arm']=='simple_imu_only':assert all(v==0 for v in d.values())
                    changes.append(dict(arm=entry['arm'],training_seed=entry['training_seed'],motion_id=mid,first=a,second=b,metrics=d))
            for pi,prompt in enumerate(plan['prompts']):
                examples=[dict(ex,tokens=prompt['tokens'],caption_length=prompt['caption_length']) for ex in plan['examples']]
                emb,move=co_embeddings(evaluator,vectorizer,examples,[features[(ex['motion_id'],prompt['variant'])] for ex in examples],means,guard)
                np.testing.assert_allclose(emb,np.repeat(prompt_emb[pi:pi+1],8,axis=0),atol=2e-5,rtol=0)
                for i,ex in enumerate(examples):
                    row=next(r for r in newrows if r['motion_id']==ex['motion_id'] and r['variant']==prompt['variant'])
                    row['metrics'].update(text_preference(move[i],prompt_emb,pi))
                    row['motion_embedding']=move[i].tolist()
            for row in newrows:
                mid,variant=row['motion_id'],row['variant'];m=motions[(mid,variant)]
                with np.load(verify(row['source'])) as z:
                    np.testing.assert_array_equal(z['motion'][0],m)
                    decoded=recover_from_ric(torch.from_numpy((z['normalized_humanml263'][0,:,0].T*std+mean)[None,None]),22).view(-1,22,3).numpy()
                    np.testing.assert_allclose(decoded,m,atol=2e-5,rtol=0)
                for key,value in edit_metrics(m,items[mid]['gt']).items():
                    if isinstance(value,(int,float)):
                        np.testing.assert_allclose(row['metrics'][key],value,atol=1e-10,rtol=1e-10);numeric_replays+=1
                applicable=[c for c in changes if c['arm']==row['arm'] and c['training_seed']==row['training_seed'] and c['motion_id']==mid and variant in [c['first'],c['second']]]
                for key in ['head_relative_edit_RMS_m','arm_relative_edit_RMS_m','unobserved_relative_edit_RMS_m']:
                    row['metrics'][key]=float(np.mean([c['metrics'][key] for c in applicable]))
                compact(OUT/'cases'/entry['id']/variant/(mid+'.json'),dict(motion=m.tolist(),metrics=row['metrics'],provenance=row))
            rows+=newrows;write(OUT/'passes'/(entry['id']+'.json'),dict(**entry,rows=newrows))
            live=read(OUT/'live.json');live['summary'].update(summarize(rows));write(OUT/'live.json',live);publish()
        assert status['predictions']==66 and status['display_rows']==144 and status['semantic_batches']==18 and len(parity)==24
        write(OUT/'results.json',dict(status='completed',rows=rows,summary=summarize(rows),interventions=changes,scope=read(OUT/'live.json')['summary_scope']))
        write(DELIVERY/'numeric_delivery.json',dict(status='passed',parity_replays=24,parity_max_abs=max(r['feature_max_abs'] for r in parity),
            numeric_replays=numeric_replays,new_predictions=66,reused_text_exact_caption=6,unique_IMU_only_references=24,display_rows=144,
            independent_RIC_decode_atol=2e-5,IMU_only_cross_caption_displacement_exact_zero=True,cuda_used=True,peak_allocated_bytes=torch.cuda.max_memory_allocated(),formal_test_admitted=False))
        status.update(phase='browser');publish()
        subprocess.run(['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_direct_text_edits_20261102_v2.cjs'),str(DELIVERY/'browser'),'--completed'],cwd=ROOT,check=True,timeout=600)
        assert read(DELIVERY/'browser/browser_check.json')['status']=='passed'
        status.update(status='completed',phase='completed');publish()
        live=read(OUT/'live.json');live['progress']=None;write(OUT/'live.json',live)
        write(OUT/'completion_delivery.json',dict(status='passed',numeric=artifact(DELIVERY/'numeric_delivery.json'),browser=artifact(DELIVERY/'browser/browser_check.json'),results=artifact(OUT/'results.json'),human_semantics_passed=False))
        print(json.dumps(status),flush=True)
    except BaseException as e:
        status.update(status='failed',failure=dict(type=type(e).__name__,message=str(e)));write(RUN/'queue_status.json',status)
        live=read(OUT/'live.json');live.update(status='failed',failure=status['failure']);write(OUT/'live.json',live);raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','execute']);a=p.parse_args();globals()[a.action]()
