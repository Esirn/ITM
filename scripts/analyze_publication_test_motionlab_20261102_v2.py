#!/usr/bin/env python3
"""Incremental CPU metric/semantic audits; FID only for complete512-source populations."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import sys
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,artifact,read,verify
from itm.models.publication_motionlab import convert_features,addressed_seed
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from run_publication_robustness import load_item,augment_retrieval
from publication_robustness import motion_metrics
from run_publication_injection_full_v2 import co_embeddings
from publication_head_full_metrics import fid_low_rank
from publication_head_fid_verification import covariance_support_fid
from evaluate_head_semantics import load_evaluator
from baseline_test_common_20261102 import summarize,source_effects
from run_publication_test_motionlab_20261102_v2 import PROTOCOL,RUN,OUT,DELIVERY


def analyze(stage,first=False):
    torch.set_num_threads(2);plan=read(PROTOCOL/'plan.json');science=read(verify(plan['scientific_plan']));old=read(verify(plan['training_plan']))
    selected=[j for j in plan['jobs'] if j['stage']<=stage and (not first or j['stage']==1 and j['group']==0)]
    assert len(selected)==(4 if first else stage*64)
    dataset=read(verify(plan['dataset']));mean,std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    native_mean,native_std=[np.load(Path(old['runtime_root'])/'datasets/all'/n).astype(np.float32) for n in ['Mean.npy','Std.npy']]
    inputs={r['motion_id']:load_item(r) for r in plan['examples']}
    evaluator,vectorizer=load_evaluator(science,torch.device('cpu'))
    from train_mdm_imu_control import _legacy_compatibility
    _legacy_compatibility()
    from data_loaders.humanml.scripts.motion_process import recover_from_ric
    means=[mean,std]+[np.load(verify(science['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
    with np.load(verify(science['semantic_reference'])) as z:gt_text=z['text'].copy();gt_motion=z['gt'].copy()
    counter=type('Counter',(),{'state':dict(semantic_batches=0),'check':lambda self:None})()
    rows=[];group_audits=[];populations=defaultdict(list);noise={};native_text={};new_scalars=0
    for job in selected:
        path=OUT/'groups'/(job['id']+'.json');audit_path=OUT/'group-audits'/(job['id']+'.json')
        group=read(path)
        for k in ['id','arm','training_seed','sampling_seed','group','indices','checkpoint']:assert group[k]==job[k]
        assert len(group['rows'])==32
        if not audit_path.exists():
            features=[];scalar=0;decode_error=0.
            for r in group['rows']:
                ex=next(e for e in plan['examples'] if e['motion_id']==r['motion_id'])
                assert r['input']==ex['input'] and r['checkpoint']==job['checkpoint']
                with np.load(verify(r['source'])) as z:
                    assert z['frame_mask'].all();motion=z['motion'][0];f=z['normalized_humanml263'][0,:,0].T.copy();native=z['native_motionlab263']
                    np.testing.assert_array_equal(convert_features(native,native_mean,native_std,mean,std),f)
                assert motion.shape==(ex['frames'],22,3) and f.shape==(ex['frames'],263)
                with torch.inference_mode():decoded=recover_from_ric(torch.from_numpy((f*std+mean)[None,None]),22).view(-1,22,3).numpy()
                decode_error=max(decode_error,float(np.abs(decoded-motion).max()));assert decode_error<2e-5
                for k,v in motion_metrics(motion,inputs[r['motion_id']],mean,std).items():
                    if v is None:assert r['metrics'][k] is None
                    else:np.testing.assert_allclose(v,r['metrics'][k],atol=1e-10,rtol=1e-10);scalar+=1
                page=read(OUT/'cases'/job['population']/(r['motion_id']+'.json'));np.testing.assert_array_equal(page['motion'],motion)
                assert r['native_noise_seed']==addressed_seed(old['checkpoint']['sha256'],r['sampling_seed'],r['motion_id'])
                features.append(f)
            assert scalar==992
            examples=[plan['examples'][i] for i in job['indices']]
            a,b=co_embeddings(evaluator,vectorizer,examples,features,means,counter)
            np.testing.assert_allclose(a,gt_text[job['indices']],atol=2e-5,rtol=0)
            augment_retrieval(group['rows'],a,b,[dict(candidates=list(range(32)),query_count=32)])
            for r in group['rows']:
                r.pop('text_embedding');r.pop('motion_embedding')
                page_path=OUT/'cases'/job['population']/(r['motion_id']+'.json');page=read(page_path)
                page.update(metrics=r['metrics'],provenance=r);compact(page_path,page)
            embedding=OUT/'embeddings'/(job['id']+'.npz');embedding.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(embedding,ids=np.array([r['motion_id'] for r in group['rows']]),text=a,motion=b)
            group['embeddings']=artifact(embedding);compact(path,group)
            write(audit_path,dict(status='passed',group=artifact(path),embeddings=artifact(embedding),scalar_replays=scalar,
                independent_RIC_decode_max_abs_m=decode_error,semantic_group_sources=32,formal_test_admitted=False))
            new_scalars+=scalar
        audit=read(audit_path);assert audit['status']=='passed';verify(audit['group']);verify(audit['embeddings'])
        group=read(path);group_audits.append(artifact(audit_path));populations[job['population']].append(group)
        for r in group['rows']:
            nk=(r['motion_id'],r['sampling_seed'])
            if nk in noise:assert noise[nk]==r['native_noise_seed']
            if r['motion_id'] in native_text:assert native_text[r['motion_id']]==r['native_text_feature_sha256']
            noise[nk]=r['native_noise_seed'];native_text[r['motion_id']]=r['native_text_feature_sha256']
            rows.append(r)
    expected=128 if first else stage*2048;assert len(rows)==expected
    assert len(noise)==(32 if first else stage*512)
    complete={};checks=[];ids=[e['motion_id'] for e in plan['examples']]
    for pid,groups in populations.items():
        if len(groups)!=16:assert first;continue
        population_path=OUT/'population-audits'/(pid+'.json')
        if not population_path.exists():
            lookup={}
            for g in groups:
                with np.load(verify(g['embeddings'])) as z:
                    for mid,value in zip(z['ids'].tolist(),z['motion']):assert mid not in lookup;lookup[mid]=value
            assert set(lookup)==set(ids)
            motion=np.stack([lookup[mid] for mid in ids]);fid=fid_low_rank(gt_motion,motion)
            independent,support=covariance_support_fid(gt_motion.astype(float),motion.astype(float))
            np.testing.assert_allclose(fid,independent,atol=1e-7,rtol=0)
            rng=np.random.RandomState(20261213);a,b=[rng.choice(512,300,replace=False) for _ in range(2)]
            div=float(np.linalg.norm(motion[a].astype(float)-motion[b].astype(float),axis=-1).mean())
            write(population_path,dict(status='passed',population=pid,metrics=dict(FID_512=fid,Diversity_300=div,sources=512),
                independent_FID=independent,covariance_support=support,groups=[artifact(OUT/'groups'/(g['id']+'.json')) for g in groups]))
        check=read(population_path);assert check['status']=='passed'
        for ref in check['groups']:verify(ref)
        complete[pid]=check['metrics'];checks.append(artifact(population_path))
    summary=summarize(rows);keys=['observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s',
        'root_relative_MPJPE_m','head_or_wrists_position_joint_proxy_m','root_path_RMSE_m','matching_score','R_precision_top1_32candidate',
        'jerk_absolute_m_s3','floor_penetration_mean_proxy_m','GT_contact_horizontal_speed_proxy_m_s']
    effects={} if first else source_effects(rows,[('motionlab_imu','motionlab_text')],keys)
    fid_summary={}
    for arm in ['motionlab_text','motionlab_imu']:
        chosen=[(pid,v) for pid,v in complete.items() if pid.startswith(arm+'-')]
        if not chosen:continue
        seeds=sorted({int(pid.split('-')[1]) for pid,v in chosen});fid_summary[arm]={}
        for key in ['FID_512','Diversity_300']:
            values=[np.mean([v[key] for pid,v in chosen if int(pid.split('-')[1])==seed]) for seed in seeds]
            fid_summary[arm][key]=dict(mean=float(np.mean(values)),training_seed_std=float(np.std(values,ddof=1)) if len(values)>1 else None)
    scope='固定首32来源、首采样；三个IMU训练种子，128输出。无部分来源FID，不能代表完整512或最终3×3。' if first else f'相同512来源、三个控制训练种子、前{stage}次采样；控制模型先平均采样再报告训练SD，文本模型不复制训练种子。FID逐完整群体计算；本表不包含尚未核验的后续阶段。'
    label='first' if first else f'stage{stage}'
    report=dict(status='first_group_provisional' if first else 'completed_stage_provisional',stage=stage,sources=32 if first else 512,
        outputs=len(rows),summary=summary,effects=effects,populations=complete,FID_summary=fid_summary,
        rows=[{k:r[k] for k in ['arm','training_seed','sampling_seed','motion_id','metrics','native_noise_seed']} for r in rows],
        source_bootstrap_resamples=2000,source_bootstrap_seed=20261021,formal_test_admitted=False,annotation_review='pending')
    report_path=OUT/'reports'/(label+'.json');write(report_path,report);write(OUT/'results.json',report)
    live=read(OUT/'live.json');live.update(summary=summary,effects=effects,population_metrics=complete,FID_summary=fid_summary,
        summary_scope=scope,validated_samples=len(rows));write(OUT/'live.json',live)
    numeric=dict(status='passed',stage=stage,first=first,sources=32 if first else 512,samples=len(rows),groups=len(selected),
        new_motion_quality_scalar_replays=new_scalars,total_inherited_and_new_scalar_replays=len(rows)*31,
        noise_groups=len(noise),native_text_feature_hashes_equal=True,group_audits=group_audits,population_checks=checks,
        results=artifact(report_path),pooled_FID_computed=False,model_calls=0,formal_test_admitted=False)
    write(DELIVERY/(label+'_numeric.json'),numeric)
    print(json.dumps(dict(status='passed',stage=stage,first=first,outputs=len(rows),population_count=len(complete),FID_summary=fid_summary)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',type=int,choices=[1,2,3],required=True);p.add_argument('--first',action='store_true');a=p.parse_args();analyze(a.stage,a.first)
