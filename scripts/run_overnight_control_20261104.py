#!/usr/bin/env python3
"""User-authorized overnight development queue, bounded by an absolute UTC stop."""
import argparse,fcntl,json,os,signal,subprocess,sys,time,shutil
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,encode_control,array_sha
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from baseline_test_common_20261102 import unique_artifacts,summarize,source_effects
from overnight_control_helpers_20261104 import jobs,conditioning_item,observation,apply_head_orientation,SEEDS,DRAWS
from imu_observation_metrics_20261103_v3 import orientation_angles_deg,PRIMARY_OPERATOR

PROTOCOL=ROOT/'docs/itm_rework/protocol/overnight_control_20261104_v1'
RUN=ROOT/'outputs/itm_rework/method/overnight_control_authorized_20261104_v1'
OUT=ROOT/'outputs/itm_rework/analysis/overnight-control-20261104-v1'
MM=ROOT/'docs/itm_rework/protocol/publication_multimodality_20261019_v1/plan.json'
FULL=ROOT/'docs/itm_rework/protocol/publication_head_full_20261014_v1/plan.json'
CN=ROOT/'docs/itm_rework/protocol/publication_controlnet_full_20261016_v1/plan.json'
CONDITIONS=ROOT/'docs/itm_rework/protocol/publication_conditions_20261015_v1/plan.json'
POSE=ROOT/'docs/itm_rework/protocol/publication_imuposer_formal_20261017_v2/plan.json'
CALIBRATION=ROOT/'outputs/itm_rework/analysis/imu-observation-metrics-20261103-v3/train_calibration.json'
STOP_UTC='2026-11-04T02:01:41+00:00'


def prepare():
    assert not any(p.exists() for p in [PROTOCOL,RUN,OUT])
    mm,full,cn,conditions,pose=map(read,[MM,FULL,CN,CONDITIONS,POSE]);ds=read(verify(full['dataset']))
    examples=full['examples'];ids={e['motion_id'] for e in examples};common=conditions['common_ids']
    assert len(examples)==157 and len(common)==103 and set(common)<=ids
    models=[m for m in mm['models'] if m['arm']=='controlnet'];assert len(models)==3
    refs=[];dependencies=[artifact(p) for p in [Path(__file__),MM,FULL,CN,CONDITIONS,POSE,CALIBRATION,
        ROOT/'scripts/overnight_control_helpers_20261104.py',ROOT/'tests/test_overnight_control_20261104.py',
        ROOT/'scripts/imu_observation_metrics_20261103_v3.py',ROOT/'scripts/run_publication_multimodality.py',
        ROOT/'scripts/mdm_ric_only_runtime.py',ROOT/'scripts/run_mdm_correction_worker.py',
        ROOT/'scripts/publication_robustness.py',ROOT/'scripts/publication_head_full_metrics.py',ROOT/'scripts/evaluate_head_semantics.py',
        ROOT/'src/itm/models/mdm_sampling.py',ROOT/'src/itm/models/mdm_imu_control.py',ROOT/'src/itm/models/mdm_controlnet_baseline.py',
        ROOT/'src/itm/demo/static/overnight-control-20261104.html',ROOT/'src/itm/demo/static/overnight-control-20261104.js',
        ROOT/'scripts/check_overnight_control_20261104.cjs']]+[full['dataset'],ds['motion_mean'],ds['motion_std']]+list(full['semantic_assets'].values())
    for group,planpath in [('publication_head_full_authorized_20261014_v1',FULL),('publication_controlnet_full_authorized_20261016_v1',CN)]:
        p=read(planpath)
        for job in p['jobs']:
            if job['arm'] not in ['MDM','absolute','controlnet']:continue
            pp=ROOT/'outputs/itm_rework/method'/group/job['id']/'artifacts/pass.json';passed=read(pp)
            rows=[{k:r[k] for k in ['motion_id','source','metrics','training_seed','sampling_seed','checkpoint']} for r in passed['rows']]
            for dst,src in zip(rows,passed['rows']):dst['random_plan_id']=src['random_plans'][0]['random_plan_id']
            assert len(rows)==157
            refs.append(dict(id=job['id'],arm=job['arm'],training_seed=job['training_seed'],sampling_seed=job['sampling_seed'],rows=rows,
                pass_artifact=artifact(pp),embeddings=passed['embeddings']))
            dependencies += [artifact(pp),passed['embeddings']]+[r['source'] for r in rows]
    assert len(refs)==21
    oldcfg=ROOT/'outputs/itm_rework/analysis/controlnet-research-probe-20261103-v2/passes/conditional_text_cfg.json';old=read(oldcfg)
    reused_cfg=[{k:r[k] for k in ['motion_id','source','checkpoint','training_seed','sampling_seed']} for r in old['rows']];assert len(reused_cfg)==32
    original_paired=next(r for r in refs if r['arm']=='controlnet' and r['training_seed']==SEEDS[0] and r['sampling_seed']==DRAWS[0])
    for row in old['rows']:
        assert row['random_plan'][0]['random_plan_id']==next(r['random_plan_id'] for r in original_paired['rows'] if r['motion_id']==row['motion_id'])
    dependencies += [artifact(oldcfg)]+[r['source'] for r in reused_cfg]
    text_cache=read(ROOT/'docs/itm_rework/protocol/publication_direct_formal_20261016_v1/plan.json')['text_cache'];dependencies.append(text_cache)
    by_id={e['motion_id']:e for e in examples};donors={mid:by_id[conditions['donors'][mid]] for mid in common}
    for mid,donor in donors.items():
        assert donor['frames']==by_id[mid]['frames'] and donor['source_group_id']!=by_id[mid]['source_group_id']
        with np.load(verify(donor['input'])) as a,np.load(verify(by_id[mid]['input'])) as b:np.testing.assert_array_equal(a['timestamps'],b['timestamps'])
    orientation_refs=[]
    for seed in SEEDS:
        p=ROOT/f'outputs/itm_rework/method/publication_imuposer_formal_authorized_20261017_v2/{seed}/artifacts/pass.json';d=read(p)
        rr=[{k:r[k] for k in ['motion_id','source','checkpoint']} for r in d['rows']];assert len(rr)==157
        orientation_refs.append(dict(training_seed=seed,rows=rr,pass_artifact=artifact(p)))
        dependencies += [artifact(p)]+[r['source'] for r in rr]
    for r in read(verify(pose['snapshot']))['files']:dependencies.append(r['copy'])
    dependencies += [pose['body_asset'],pose['snapshot']]+[e['input'] for e in examples]+[m['checkpoint'] for m in models]
    dependencies=unique_artifacts(dependencies)
    for a in dependencies:verify(a)
    matrix=jobs(models);calibration=read(CALIBRATION)
    protected=read(ROOT/'docs/itm_rework/DISCUSSION_PROTOCOL_CHECK_20261012.json')['protected_material']
    protected.update({a['path']:a['sha256'] for a in read(ROOT/'docs/itm_rework/protocol/head32_semantics_20261014_v2/audit.json')['artifacts'] if a['path'].startswith('paper/')})
    notes=[
        'User explicitly authorized about10h server work while resting. Absolute stop2026-11-04 02:01:41UTC /10:01:41UTC+8. Prefer physicalcuda:1; no other processes interrupted.',
        'Development train/val only; no new training, no512test tuning. Frozen MDM/CLIP/ControlNet final8000 weights, unchanged1000DDPM and addressed per-source noise.',
        'Core: all157 three seeds xthree draws conditional-textCFG; all157 IMU-only and103 same-duration mismatchedIMU three seeds xtwo draws. Optional third draw of both controls admitted as one complete suffix by time budget only, never by scores.',
        'Maximum3753 condition outputs,32 existing conditionalCFG predictions reused ->3721 new. Core2973 outputs,32 reused ->2941 new. Original3297 MDM/absolute/pairedControlNet outputs reused separately; no best-of or retraining.',
        'CurrentCFG=(2.5,1,1); conditional-textCFG=(2.5,1,2.5). Known guidance composition, not claimed novel. IMU-only changes text presence only; mismatch changes head slot4 only with identical timestamps, no time stretching.',
        'Conditional headtranslation acceleration evaluated with actual suppliedR/a. Mismatch also reports clean reference and unchanged-paired-output scored against donor. OriginalGT position error is counterfactual diagnostic, not suppliedIMU compliance.',
        'MissingIMU under strict frozen-base gate is nativeMDM; outputs reused and startup parity checked, not regenerated or counted as extra independent training seeds.',
        'Paired/full157 and common103 populations kept separate. Matching/R-precision, populationFID/Diversity and quality proxies evaluated on complete groups; no premature partialFID or pooled different conditions.',
        'Acceleration uses train-only frozen calibration, primary20->30->20 operator and fixed mean-template lever. Independent orientation/fullIMU scores unsupported for263 model outputs; no GT root,shape or fitted per-sample transforms.',
        'CPU orientation audit uses saved IMUPoser localrotations and mean-shape FK, not new predictions. Explicit head orientation override is hard control, not a learned improvement; verify nonhead joint positions unchanged. Absolute translation/acceleration unsupported there.',
        'Every complete group gets scalar/decoder/embedding verification and real-browser motion checks before the next group. First failure stops; no automatic failure retry, no paper edits or automatic method adoption.',
        'Full formal3draw result exists only if optional suffix finishes. Budget stop preserves completed groups and denominators; it does not mean method failure or successful completion of unfinished work.']
    PROTOCOL.mkdir(parents=True);OUT.mkdir(parents=True)
    plan=dict(version='overnight-control-20261104-v1',dataset=full['dataset'],common=full['common'],semantic_assets=full['semantic_assets'],mdm_root=full['mdm_root'],
        examples=examples,common_ids=common,donors=donors,models=models,jobs=matrix,references=refs,reused_cfg=reused_cfg,text_cache=text_cache,
        calibration=artifact(CALIBRATION),tau_acceleration_m_s2=calibration['operators'][PRIMARY_OPERATOR]['reference_threshold_m_s2'],
        lever=read(ROOT/'outputs/itm_rework/analysis/modality-stage1-20261103-v1/measurement_audit.json')['fixed_lever_m'],
        orientation_references=orientation_refs,body_asset=pose['body_asset'],official_snapshot=pose['snapshot_directory'],preferred_gpu_uuid=mm['preferred_gpu_uuid'],
        stop_utc=STOP_UTC,expected_artifacts=dependencies,protected_hashes=protected,notes=notes,
        budget=dict(maximum_new_samples=3721,core_new_samples=2941,parity_samples=10,training_updates=0,maximum_jobs=27,core_jobs=21,
            memory_bytes=8*1024**3,minimum_free_bytes=15*1024**3,maximum_output_bytes=5*1024**3,per_job_seconds=3600,
            first_failure_stop=True,automatic_failure_retry=False))
    write(PROTOCOL/'plan.json',plan)
    write(OUT/'live.json',dict(status='prepared',phase='prepared',plan=artifact(PROTOCOL/'plan.json'),examples=examples,common_ids=common,
        jobs=matrix,completed_jobs=[],completed_new_samples=0,total_new_samples=3721,stop_utc=STOP_UTC,notes=notes,summary={},progress=None))
    print(json.dumps(dict(status='prepared',jobs=27,new_samples=3721,core_samples=2941,stop_utc=STOP_UTC,dependencies=len(dependencies))),flush=True)


def load_items(plan):
    result={}
    for ex in plan['examples']:
        with np.load(verify(ex['input'])) as z:result[ex['motion_id']]={k:z[k].copy() for k in ['motion','gt','imu','reference','timestamps','acceleration','orientation']}
        result[ex['motion_id']]['text']=ex['caption']
    return result


def observation_fields(motion,clean,supplied,plan,paired_motion=None,imu_present=True):
    metrics={};curves={}
    for name,item in [('input',supplied),('clean_reference',clean)]:
        s,a,error,valid=observation(motion,item,plan['lever'],plan['tau_acceleration_m_s2'])
        metrics.update({name+'_acceleration_'+k:v if name!='input' or imu_present else None for k,v in s.items()})
        curves[name]=dict(predicted_acceleration=a.tolist(),error=error.tolist(),valid=valid.tolist())
    if paired_motion is not None:
        s,*_=observation(paired_motion,supplied,plan['lever'],plan['tau_acceleration_m_s2'])
        metrics.update({'paired_output_to_supplied_acceleration_'+k:v for k,v in s.items()})
    return metrics,curves


def finish_pass(plan,job,rows,text,embedding,gt_embedding):
    from publication_head_full_metrics import retrieval_groups,retrieval_scores,fid_low_rank,metric_mean
    from scipy.spatial.distance import pdist
    mid_order=[r['motion_id'] for r in rows];metrics={};scopes={}
    for scope,indices in [('all157',list(range(len(rows))))] if len(rows)==157 else [('common103',list(range(len(rows))))]:
        scopes[scope]=indices
    if len(rows)==157:scopes['common103']=[i for i,r in enumerate(rows) if r['motion_id'] in plan['common_ids']]
    populations={}
    for scope,idx in scopes.items():
        rr=[dict(rows[i],metrics=dict(rows[i]['metrics'])) for i in idx];tt,ee,gg=[v[idx].astype(np.float64) for v in [text,embedding,gt_embedding]]
        matching,ranks=retrieval_scores(tt,ee,retrieval_groups(len(rr)))
        for i,r in enumerate(rr):r['metrics'].update(matching_score=float(matching[i]),retrieval_rank_32candidate=int(ranks[i]),**{f'R_precision_top{k}_32candidate':float(ranks[i]<=k) for k in [1,2,3]})
        mm=metric_mean([r['metrics'] for r in rr]);mm['FID_fullbody']=dict(mean=fid_low_rank(gg,ee),valid_sources=len(rr),total_sources=len(rr))
        rng=np.random.RandomState(20261104);count=150 if len(rr)>=150 else 100;a=rng.choice(len(rr),count,replace=False);b=rng.choice(len(rr),count,replace=False)
        mm['Diversity_fixed_pairs']=dict(mean=float(np.linalg.norm(ee[a]-ee[b],axis=-1).mean()),pairs=count,valid_sources=len(rr),total_sources=len(rr))
        populations[scope]=dict(metrics=mm,rows=rr,sources=len(rr))
    # Original rows use the appropriate complete population, never copied157 ranks for103.
    scope='all157' if len(rows)==157 else 'common103';canonical=populations[scope]['rows']
    return dict(**job,rows=canonical,populations=populations,scope=scope)


def references():
    from train_mdm_imu_control import _legacy_compatibility
    from publication_robustness import motion_metrics
    plan=read(PROTOCOL/'plan.json');torch.set_num_threads(2);_legacy_compatibility();sys.path.insert(0,str(ROOT/'outputs/mdm/runtime_root'))
    from data_loaders.humanml.scripts.motion_process import recover_from_ric
    ds=read(verify(plan['dataset']));mean,std=[np.load(verify(ds[k])).astype(np.float32) for k in ['motion_mean','motion_std']];items=load_items(plan)
    checks=0;decodes=0
    for ref in plan['references']:
        rows=[]
        for r in ref['rows']:
            mid=r['motion_id'];item=items[mid]
            with np.load(verify(r['source'])) as z:m=z['motion'][0].copy();f=z['normalized_humanml263'][0,:,0].T.copy()
            decoded=recover_from_ric(torch.from_numpy((f*std+mean)[None,None]),22).view(-1,22,3).numpy();np.testing.assert_allclose(decoded,m,atol=2e-5,rtol=0);decodes+=1
            met=motion_metrics(m,item,mean,std)
            for k,v in met.items():
                if v is None:assert r['metrics'][k] is None
                else:np.testing.assert_allclose(v,r['metrics'][k],atol=1e-8,rtol=1e-8);checks+=1
            obs,curves=observation_fields(m,item,item,plan,imu_present=ref['arm']!='MDM');met.update(obs)
            compact(OUT/'reference_cases'/ref['id']/(mid+'.json'),dict(metrics=met,curves=curves,observed_acceleration=item['acceleration'][:,4].tolist(),motion_id=mid))
            rows.append(dict(arm=ref['arm'],training_seed=ref['training_seed'],sampling_seed=ref['sampling_seed'],motion_id=mid,source=r['source'],metrics=met,reused=True))
        with np.load(verify(ref['embeddings'])) as z:ids=z['ids'].tolist();idx=[ids.index(r['motion_id']) for r in rows];text=z['text'][idx];emb=z['generated'][idx];gt=z['GT'][idx]
        p=finish_pass(plan,{k:ref[k] for k in ['id','arm','training_seed','sampling_seed']},rows,text,emb,gt)
        compact(OUT/'passes'/(ref['id']+'.json'),p)
    assert decodes==3297
    write(OUT/'references_delivery.json',dict(status='passed',unique_existing_predictions=3297,decoder_replays=decodes,scalar_replays=checks,primary_operator=PRIMARY_OPERATOR))
    publish_summary(plan)
    print(json.dumps(dict(status='passed',existing_predictions=3297,scalar_replays=checks)),flush=True)


def orientation():
    from itm.models.publication_imuposer import load_official
    plan=read(PROTOCOL/'plan.json');torch.set_num_threads(2);_,_,body=load_official(plan['official_snapshot'],verify(plan['body_asset']),'cpu')
    assert body.parent[15]==12 and not any(p==15 for p in body.parent)
    items=load_items(plan);rows=[];joint_max=0.;orientation_max=0.
    for ref in plan['orientation_references']:
        for row in ref['rows']:
            mid=row['motion_id'];item=items[mid]
            with np.load(verify(row['source'])) as z:local=z['local_rotation'].copy();old=z['motion'][0].copy()
            with torch.inference_mode():g,j=body.forward_kinematics(torch.from_numpy(local))[:2]
            g,j=g.numpy(),j.numpy();motion=j[:,:22]-j[:,:1];np.testing.assert_allclose(motion,old,atol=2e-5,rtol=0)
            target=item['orientation'][:,4];fixed=apply_head_orientation(local,g,target)
            with torch.inference_mode():gg,jj=body.forward_kinematics(torch.from_numpy(fixed))[:2]
            gg,jj=gg.numpy(),jj.numpy();position_difference=float(np.abs(jj-j).max());joint_max=max(joint_max,position_difference);assert position_difference<2e-5
            before=orientation_angles_deg(g[:,15],target);after=orientation_angles_deg(gg[:,15],target);orientation_max=max(orientation_max,float(after.max()));assert after.max()<.001
            metrics=dict(independent_head_orientation_mean_deg=float(before.mean()),hard_head_orientation_mean_deg=float(after.mean()),
                joint_position_max_change_m=position_difference,frames=len(local))
            rows.append(dict(arm='imuposer_orientation',motion_id=mid,training_seed=ref['training_seed'],sampling_seed=0,metrics=metrics))
            gt=item['gt']-item['gt'][:,:1]
            compact(OUT/'orientation'/str(ref['training_seed'])/(mid+'.json'),dict(motion_id=mid,caption=item['text'],frames=len(local),timestamps=item['timestamps'].tolist(),
                motion=motion.tolist(),GT_motion=gt.tolist(),predicted_head_orientation=g[:,15].tolist(),fixed_head_orientation=gg[:,15].tolist(),observed_head_orientation=target.tolist(),
                before_error_deg=before.tolist(),after_error_deg=after.tolist(),metrics=metrics,source=row['source'],absolute_translation_available=False))
    assert len(rows)==471
    write(OUT/'orientation/results.json',dict(status='passed',sources=157,rows=rows,summary=summarize(rows),mean_shape_decoder=True,
        joint_position_max_change_m=joint_max,hard_head_orientation_max_error_deg=orientation_max,absolute_acceleration_scored=False,
        notes=['Saved nativeIMUPoser rotations independently decoded byFK. Hard head override is an explicit output change, not an independent learned prediction.',
               'Head is a leaf. All joint positions preserved; orientation visually represented by head triad. No GT root or source shape used.']))
    print(json.dumps(dict(status='passed',orientation_outputs=471,joint_max_change_m=joint_max)),flush=True)


def setup_model(plan,seed):
    from run_publication_multimodality import load_architecture
    from itm.models.mdm_imu_control import make_text_imu_guidance_model
    ds=read(verify(plan['dataset']));mean,std=[np.load(verify(ds[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    entry=next(m for m in plan['models'] if m['training_seed']==seed)
    model,diffusion,controlled,encoder,original,handles,backbone=load_architecture(plan,entry,mean,std)
    guided=make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original);guided.eval()
    with np.load(verify(plan['text_cache'])) as z:cache=dict(zip(z['ids'].tolist(),z['text'].copy()))
    return model,diffusion,encoder,guided,backbone,cache,mean,std


def inputs(item,mid,condition,encoder,cache,donor=None):
    from run_mdm_correction_worker import batch_inputs
    changed=conditioning_item(item,condition,donor)
    _,y=batch_inputs([changed],[dict(text_present=condition!='imu_only',imu_present=condition!='imu_off')],'cuda:0')
    y['text_embed']=torch.from_numpy(cache[mid])[None,None].cuda()
    with torch.no_grad():y['imu_control'],y['imu_condition_present']=encode_control(encoder,y,mode='none')
    y.pop('imu_reference');y.pop('imu');y.update(imu_control_mode='none',text_scale=2.5,imu_scale=1.,joint_scale=2.5 if condition=='conditional_text_cfg' else 1.,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
    return y


def configure_cuda(plan):
    assert os.environ['CUDA_VISIBLE_DEVICES']==plan['preferred_gpu_uuid']
    torch.set_num_threads(2);torch.cuda.set_device(0);torch.cuda.reset_peak_memory_stats();torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True


def probe():
    from itm.models.mdm_sampling import sample_addressed_ddpm
    plan=read(PROTOCOL/'plan.json');configure_cuda(plan);items=load_items(plan);rows=[]
    for seed in SEEDS:
        model,diffusion,encoder,guided,backbone,cache,mean,std=setup_model(plan,seed)
        checks=[('paired',mid) for mid in ['001539','012696']]
        if seed==SEEDS[0]:checks += [('imu_off',mid) for mid in ['001539','012696']]+[('conditional_text_cfg',r['motion_id']) for r in plan['reused_cfg'][:2]]
        for condition,mid in checks:
            y=inputs(items[mid],mid,condition,encoder,cache)
            with torch.no_grad():f,random=sample_addressed_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],sample_seed=DRAWS[0],backbone_id=plan['common']['backbone']['sha256']);m=backbone.decode_motion(f)
            if condition=='conditional_text_cfg':reference=next(r['source'] for r in plan['reused_cfg'] if r['motion_id']==mid)
            else:
                arm='MDM' if condition=='imu_off' else 'controlnet';rr=next(r for r in plan['references'] if r['arm']==arm and r['sampling_seed']==DRAWS[0] and (arm=='MDM' or r['training_seed']==seed))
                reference=next(r['source'] for r in rr['rows'] if r['motion_id']==mid)
            with np.load(verify(reference)) as z:
                delta=float(np.abs(f.cpu().numpy()-z['normalized_humanml263']).max());dm=float(np.abs(m.cpu().numpy()-z['motion']).max())
                np.testing.assert_allclose(f.cpu().numpy(),z['normalized_humanml263'],atol=2e-5,rtol=0);np.testing.assert_allclose(m.cpu().numpy(),z['motion'],atol=2e-5,rtol=0)
            rows.append(dict(training_seed=seed,condition=condition,motion_id=mid,feature_max_abs=delta,motion_max_abs_m=dm));write(RUN/'probe_progress.json',dict(status='running',rows=rows))
        del model,diffusion,encoder,guided,backbone;torch.cuda.empty_cache()
    assert len(rows)==10
    write(OUT/'parity.json',dict(status='passed',rows=rows));print(json.dumps(dict(status='passed',historical_parity=10)),flush=True)


def publish_summary(plan):
    passes=[read(p) for p in sorted((OUT/'passes').glob('*.json'))];result={}
    for scope in ['all157','common103']:
        available=[p for p in passes if scope in p['populations']]
        rows=[r for p in available for r in p['populations'][scope]['rows']]
        summary=summarize(rows)
        for group in summary:
            selected=[p for p in available if p.get('arm',p.get('condition'))==group['arm']]
            group['complete_passes']=len(selected)
            group['training_seeds']=sorted({p['training_seed'] for p in selected})
            group['sampling_seeds']=sorted({p['sampling_seed'] for p in selected})
            group['balanced_seed_draw_matrix']=len(selected)==len(group['training_seeds'])*len(group['sampling_seeds'])
            for key in ['FID_fullbody','Diversity_fixed_pairs']:
                byseed={seed:np.mean([p['populations'][scope]['metrics'][key]['mean'] for p in selected if p['training_seed']==seed]) for seed in group['training_seeds']}
                group['metrics'][key]=dict(mean=float(np.mean(list(byseed.values()))),training_seed_std=float(np.std(list(byseed.values()),ddof=1)) if len(byseed)>1 else None,complete_population_passes=len(selected))
        result[scope]=summary
    compact(OUT/'results.json',dict(status='running_complete_groups_only',summary=result,passes=[{k:p[k] for k in ['id','arm','training_seed','sampling_seed','scope']} for p in passes],notes=plan['notes']))
    live=read(OUT/'live.json');live['summary']=result;write(OUT/'live.json',live)
    report=['# 夜间开发集实验（2026-11-04）','',f"状态：{live['status']}；已核验新组 {len(live['completed_jobs'])}/{len(plan['jobs'])}；新增预测 {live['completed_new_samples']}/{live['total_new_samples']}。",'',
        '只汇总完整来源组；157与103来源分开。种子／采样矩阵未平衡时不作正式胜负判断。朝向借助实际输入，仅评价条件平移加速度；263输出无独立朝向分数。','']
    keys=['input_acceleration_RMSE_m_s2','clean_reference_acceleration_RMSE_m_s2','matching_score','R_precision_top1_32candidate','FID_fullbody','Diversity_fixed_pairs','jerk_absolute_m_s3']
    for scope,groups in result.items():
        report+=['## '+scope,'','| 条件 | 完整组 | 来源 | 输出 | '+ ' | '.join(keys)+' |','|---|---:|---:|---:|'+ '|'.join(['---:']*len(keys))+'|']
        for g in groups:
            values=[g['metrics'].get(k,{}).get('mean') for k in keys]
            report.append('| '+g['arm']+' | '+str(g['complete_passes'])+' | '+str(g['sources'])+' | '+str(g['outputs'])+' | '+' | '.join('NA' if v is None else f'{v:.6f}' for v in values)+' |')
        report+=['']
    report+=['来源、固定权重、随机计划及运行边界见冻结plan.json；文本关闭的Matching仅为对被隐藏原标注的诊断。错配必须比较实际供体读数，原GT误差不是反事实正确性。']
    (OUT/'REPORT.md').write_text('\n'.join(report)+'\n')


class Guard:
    def __init__(self,plan,job):
        self.plan,self.job=plan,job;self.started=time.monotonic();self.deadline=read(RUN/'execution.json')['deadline_monotonic']
        self.state=dict(job=job['id'],phase='loading',samples=0,new_samples=0,reused_samples=0,mdm_calls=0,semantic_batches=0)
    def check(self):
        if time.monotonic()>=self.deadline:raise TimeoutError('Authorized overnight deadline')
        if torch.cuda.is_initialized() and torch.cuda.max_memory_allocated()>self.plan['budget']['memory_bytes']:raise MemoryError('Overnight allocation cap')
    def before_denoise(self,case,step,examples):
        self.check();assert examples==4;self.state['mdm_calls']+=1
        assert self.state['mdm_calls']<=self.job['sources']*1000
    def ensure_finite(self,value,stage):
        if isinstance(value,dict):
            for v in value.values():self.ensure_finite(v,stage)
        elif torch.is_tensor(value) and not torch.isfinite(value).all():raise FloatingPointError(stage)
    def publish(self):
        self.check();self.state['elapsed_seconds']=time.monotonic()-self.started
        self.state['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        write(RUN/'worker_status.json',self.state);live=read(OUT/'live.json');live['progress']=self.state;write(OUT/'live.json',live)


def reference_group(plan,arm,seed,draw):
    return next(r for r in plan['references'] if r['arm']==arm and r['sampling_seed']==draw and (arm=='MDM' or r['training_seed']==seed))


def job(index):
    from itm.models.mdm_sampling import sample_addressed_ddpm
    from publication_robustness import motion_metrics
    from evaluate_head_semantics import load_evaluator
    from run_publication_injection_full_v2 import co_embeddings
    plan=read(PROTOCOL/'plan.json');current=plan['jobs'][index];guard=Guard(plan,current);configure_cuda(plan)
    seed,draw,condition=current['training_seed'],current['sampling_seed'],current['condition']
    examples=[e for e in plan['examples'] if condition!='mismatched' or e['motion_id'] in plan['common_ids']]
    assert len(examples)==current['sources'];items=load_items(plan)
    model,diffusion,encoder,guided,backbone,cache,mean,std=setup_model(plan,seed)
    assert diffusion.num_timesteps==1000
    paired=reference_group(plan,'controlnet',seed,draw);paired_index={r['motion_id']:r for r in paired['rows']}
    reuse={r['motion_id']:r for r in plan['reused_cfg']} if condition=='conditional_text_cfg' and seed==SEEDS[0] and draw==DRAWS[0] else {}
    rows=[];features=[];guard.state['phase']='sampling';guard.publish()
    for ex in examples:
        guard.check();mid=ex['motion_id'];clean=items[mid];donor=items[plan['donors'][mid]['motion_id']] if condition=='mismatched' else None;supplied=donor if donor is not None else clean
        if mid in reuse:
            source=reuse[mid]['source']
            with np.load(verify(source)) as z:f=z['normalized_humanml263'].copy();m=z['motion'][0].copy()
            noise_id=paired_index[mid]['random_plan_id'];guard.state['reused_samples']+=1
        else:
            y=inputs(clean,mid,condition,encoder,cache,donor)
            with torch.no_grad():prediction,random=sample_addressed_ddpm(guided,diffusion,y=y,lengths=y['lengths'],case_ids=['publication-head-val-'+mid],sample_seed=draw,backbone_id=plan['common']['backbone']['sha256'],run_guard=guard);decoded=backbone.decode_motion(prediction)
            f=prediction.cpu().numpy();m=decoded[0].cpu().numpy();noise_id=random[0]['random_plan_id'];assert noise_id==paired_index[mid]['random_plan_id']
            rp=RUN/'random_plans'/(noise_id+'.json')
            if not rp.exists():compact(rp,random[0])
            else:assert read(rp)==random[0]
            path=RUN/'predictions'/current['id']/(mid+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(path,normalized_humanml263=f,motion=m[None],frame_mask=np.ones((1,len(m)),bool));source=artifact(path);guard.state['new_samples']+=1
        with np.load(verify(paired_index[mid]['source'])) as z:pm=z['motion'][0].copy()
        metrics=motion_metrics(m,clean,mean,std);obs,curves=observation_fields(m,clean,supplied,plan,pm);metrics.update(obs)
        row=dict(arm=condition,motion_id=mid,source=source,metrics=metrics,training_seed=seed,sampling_seed=draw,checkpoint=current['checkpoint'],
            donor_id=plan['donors'][mid]['motion_id'] if donor is not None else None,reused=mid in reuse,random_plan_id=noise_id)
        rows.append(row);features.append(f[0,:,0].T.copy())
        comparators={}
        for arm in ['MDM','absolute','controlnet']:
            group=reference_group(plan,arm,seed,draw);rr=next(r for r in group['rows'] if r['motion_id']==mid)
            with np.load(verify(rr['source'])) as z:mm=z['motion'][0].copy()
            ss,aa,ee,vv=observation(mm,supplied,plan['lever'],plan['tau_acceleration_m_s2'])
            comparators[arm]=dict(metrics=ss,predicted_acceleration=aa.tolist(),error=ee.tolist(),valid=vv.tolist())
        ss,aa,ee,vv=observation(clean['gt'],supplied,plan['lever'],plan['tau_acceleration_m_s2']);comparators['GT']=dict(metrics=ss,predicted_acceleration=aa.tolist(),error=ee.tolist(),valid=vv.tolist())
        compact(OUT/'cases'/current['id']/(mid+'.json'),dict(motion=m.tolist(),metrics=metrics,provenance=row,curves=curves,comparators=comparators,
            observed_acceleration=supplied['acceleration'][:,4].tolist(),clean_acceleration=clean['acceleration'][:,4].tolist(),donor_id=row['donor_id']))
        guard.state.update(samples=len(rows),active_case=mid);guard.publish();print(current['id'],mid,len(rows),'/',len(examples),flush=True)
    assert guard.state['mdm_calls']==guard.state['new_samples']*1000
    guard.state['phase']='semantic_evaluation';guard.publish()
    evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'))
    means=[mean,std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
    text,embedding=co_embeddings(evaluator,vectorizer,examples,features,means,guard)
    with np.load(verify(paired['embeddings'])) as z:ids=z['ids'].tolist();idx=[ids.index(e['motion_id']) for e in examples];gt=z['GT'][idx].copy();oldtext=z['text'][idx].copy()
    np.testing.assert_allclose(text,oldtext,atol=2e-5,rtol=0)
    passed=finish_pass(plan,dict(**current,arm=condition),rows,text,embedding,gt)
    ep=RUN/'embeddings'/(current['id']+'.npz');ep.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(ep,ids=np.array([e['motion_id'] for e in examples]),text=text,generated=embedding,GT=gt)
    passed['embeddings']=artifact(ep);passed['worker_counts']=guard.state
    for row in passed['rows']:
        path=OUT/'cases'/current['id']/(row['motion_id']+'.json');p=read(path);p['metrics']=row['metrics'];compact(path,p)
    compact(OUT/'passes'/(current['id']+'.json'),passed);guard.state['phase']='sampled_pending_checks';guard.publish()


def verify_job(index):
    from train_mdm_imu_control import _legacy_compatibility
    from publication_robustness import motion_metrics
    plan=read(PROTOCOL/'plan.json');current=plan['jobs'][index];passed=read(OUT/'passes'/(current['id']+'.json'));items=load_items(plan);torch.set_num_threads(2)
    _legacy_compatibility();sys.path.insert(0,str(ROOT/'outputs/mdm/runtime_root'))
    from data_loaders.humanml.scripts.motion_process import recover_from_ric
    ds=read(verify(plan['dataset']));mean,std=[np.load(verify(ds[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    rows=[];checks=0
    for row in passed['rows']:
        mid=row['motion_id'];clean=items[mid];supplied=items[row['donor_id']] if row['donor_id'] else clean
        with np.load(verify(row['source'])) as z:f=z['normalized_humanml263'][0,:,0].T.copy();m=z['motion'][0].copy()
        decoded=recover_from_ric(torch.from_numpy((f*std+mean)[None,None]),22).view(-1,22,3).numpy();np.testing.assert_allclose(decoded,m,atol=2e-5,rtol=0)
        ref=reference_group(plan,'controlnet',current['training_seed'],current['sampling_seed']);rr=next(r for r in ref['rows'] if r['motion_id']==mid)
        with np.load(verify(rr['source'])) as z:pm=z['motion'][0].copy()
        assert row['random_plan_id']==rr['random_plan_id']
        metrics=motion_metrics(m,clean,mean,std);obs,curves=observation_fields(m,clean,supplied,plan,pm);metrics.update(obs)
        for k,v in metrics.items():
            if v is None:assert row['metrics'][k] is None
            else:np.testing.assert_allclose(v,row['metrics'][k],atol=1e-8,rtol=1e-8);checks+=1
        rows.append(dict(row,metrics=metrics))
    with np.load(verify(passed['embeddings'])) as z:replay=finish_pass(plan,dict(**current,arm=current['condition']),rows,z['text'],z['generated'],z['GT'])
    for scope,p in replay['populations'].items():
        for k,v in p['metrics'].items():
            expected=passed['populations'][scope]['metrics'][k]
            if v['mean'] is None:assert expected['mean'] is None
            else:np.testing.assert_allclose(v['mean'],expected['mean'],atol=1e-8,rtol=1e-8)
    assert len(rows)==current['sources'] and passed['worker_counts']['mdm_calls']==passed['worker_counts']['new_samples']*1000
    write(RUN/'checks'/(current['id']+'-numeric.json'),dict(status='passed',sources=len(rows),scalar_replays=checks,decoder_replays=len(rows),embeddings_reaggregated=True,new_samples=passed['worker_counts']['new_samples']))


def execute():
    assert not RUN.exists();plan=read(PROTOCOL/'plan.json');RUN.mkdir();start=time.monotonic();stop=datetime.fromisoformat(plan['stop_utc']);remaining=(stop-datetime.now(timezone.utc)).total_seconds();assert remaining>0
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    for a in plan['expected_artifacts']:verify(a)
    def protected():
        for path,sha in plan['protected_hashes'].items():assert artifact(ROOT/path)['sha256']==sha,path
    protected();deadline=start+remaining
    write(RUN/'execution.json',dict(plan=artifact(PROTOCOL/'plan.json'),deadline_monotonic=deadline,stop_utc=plan['stop_utc'],pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def live_status(status,phase,**extra):
        live=read(OUT/'live.json');live.update(status=status,phase=phase,**extra);write(OUT/'live.json',live);write(RUN/'queue_status.json',dict(status=status,phase=phase,elapsed_seconds=time.monotonic()-start,**extra))
    def resource_gate():
        if shutil.disk_usage(ROOT).free<plan['budget']['minimum_free_bytes']:raise OSError('Overnight free disk safety reserve')
        size=sum(p.stat().st_size for root in [RUN,OUT] for p in root.rglob('*') if p.is_file())
        if size>plan['budget']['maximum_output_bytes']:raise OSError('Overnight output size cap')
    def command(name,args,seconds=3600,cpu=False):
        resource_gate();timeout=min(seconds,deadline-time.monotonic());
        if timeout<=0:raise TimeoutError('Authorized overnight deadline')
        with (RUN/(name+'.log')).open('x') as log:
            child=subprocess.Popen(args,cwd=ROOT,env=dict(env,CUDA_VISIBLE_DEVICES='' if cpu else env['CUDA_VISIBLE_DEVICES']),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(RUN/(name+'-process.json'),dict(pid=child.pid,command=args))
            try:code=child.wait(timeout=timeout)
            except BaseException:os.killpg(child.pid,signal.SIGKILL);child.wait();raise
        if code:raise RuntimeError(name+' failed; see '+str(RUN/(name+'.log')))
    script=str(Path(__file__).resolve());node='/home/a200/miniconda3/bin/node';checker=str(ROOT/'scripts/check_overnight_control_20261104.cjs');optional_admitted=False
    try:
        from itm_contended_gpu_preflight import preflight_gpu
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=RUN/'preflight')
            for name in ['references','orientation','probe']:
                live_status('running',name);command(name,[sys.executable,script,name],1200,cpu=name!='probe')
            live_status('running','initial_frontend');command('initial-browser',[node,checker,str(RUN/'checks/browser-initial'),'--job','paired'],600,cpu=True)
            durations=[]
            from overnight_control_helpers_20261104 import admission_seconds
            for index,current in enumerate(plan['jobs']):
                needed=current['sources']-(32 if index==0 else 0);per_sample=float(np.mean(durations)) if durations else 9.
                if current['optional'] and not optional_admitted:
                    needed_suffix=sum(j['sources'] for j in plan['jobs'][index:]);estimate=admission_seconds(needed_suffix,per_sample)+len(plan['jobs'][index:])*45
                    if deadline-time.monotonic()<estimate:
                        live_status('budget_complete','optional_suffix_not_admitted',skipped_jobs=[j['id'] for j in plan['jobs'][index:]],admission_estimate_seconds=estimate);break
                    optional_admitted=True
                if deadline-time.monotonic()<admission_seconds(needed,per_sample):
                    live_status('budget_partial','insufficient_time_for_complete_group',skipped_jobs=[j['id'] for j in plan['jobs'][index:]]);break
                started=time.monotonic();live_status('running','sampling',active_job=current['id']);command(current['id'],[sys.executable,script,'job','--index',str(index)])
                live_status('running','quantitative_check',active_job=current['id']);command(current['id']+'-numeric',[sys.executable,script,'verify_job','--index',str(index)],600,cpu=True)
                live_status('running','frontend_check',active_job=current['id']);command(current['id']+'-browser',[node,checker,str(RUN/'checks'/('browser-'+current['id'])),'--job',current['id']],600,cpu=True)
                passed=read(OUT/'passes'/(current['id']+'.json'));live=read(OUT/'live.json');live['completed_jobs'].append(current['id']);live['completed_new_samples']+=passed['worker_counts']['new_samples'];live['progress']=None;write(OUT/'live.json',live)
                durations.append((time.monotonic()-started)/max(1,needed));publish_summary(plan);protected()
            else:live_status('completed','completed',progress=None)
        protected();publish_summary(plan);live=read(OUT/'live.json')
        write(OUT/'completion_delivery.json',dict(status=live['status'],completed_jobs=len(live['completed_jobs']),new_samples=live['completed_new_samples'],protected_files=len(plan['protected_hashes']),automatic_method_adoption=False,training_updates=0,stopped_utc=datetime.now(timezone.utc).isoformat()))
    except BaseException as e:
        live_status('failed','first_failure_stop',failure=dict(type=type(e).__name__,message=str(e)));publish_summary(plan);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','references','orientation','probe','job','verify_job','execute']);parser.add_argument('--index',type=int);args=parser.parse_args()
    if args.action in ['job','verify_job']:globals()[args.action](args.index)
    else:globals()[args.action]()
