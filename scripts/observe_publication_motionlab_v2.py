#!/usr/bin/env python3
"""CPU semantic/metric/identity delivery for the new MotionLab population."""
import argparse
import csv
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact
from itm.models.publication_motionlab import flow_timestep,convert_features
from itm.metrics.canonical_b0 import evaluate_motion
from itm.metrics.sensor_relative import evaluate_sensor_relative
from analyze_head_condition_contribution import quality_proxy
from run_expanded_canonical_training import write
from evaluate_head_semantics import load_evaluator
from run_publication_head_full import co_embeddings
from publication_head_full_metrics import metric_mean,retrieval_scores
from publication_head_fid_verification import covariance_support_fid


def aggregate(passes):
    output={}
    for arm in ['motionlab_text','motionlab_imu']:
        selected=[p for p in passes if p['arm']==arm]
        if not selected:continue
        seeds=sorted({p['training_seed'] or 0 for p in selected});row={}
        for k in selected[0]['metrics']:
            values=[]
            for seed in seeds:
                v=[p['metrics'][k]['mean'] for p in selected if (p['training_seed'] or 0)==seed and p['metrics'][k]['mean'] is not None]
                if v:values.append(float(np.mean(v)))
            row[k]=dict(mean=float(np.mean(values)) if values else None,training_seed_std=float(np.std(values,ddof=1)) if len(values)>1 else None,
                valid_training_seeds=len(values) if arm=='motionlab_imu' else 0,sampling_repeats=len(selected))
        output[arm]=row
    return output


def analyze(plan_path,run,output,deadline):
    torch.set_num_threads(2);plan=read(plan_path);public=Path(plan['analysis_directory']);live=read(public/'live.json');assert live['status']=='completed'
    for a in plan['expected_artifacts']:verify(a)
    dataset=read(verify(plan['dataset']));records={r['motion_id']:r for r in dataset['records']};mdm_mean,mdm_std=[np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean','motion_std']]
    means=[mdm_mean,mdm_std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ['evaluator_mean','evaluator_std']]
    native_mean,native_std=[np.load(Path(plan['runtime_root'])/'datasets/all'/name).astype(np.float32) for name in ['Mean.npy','Std.npy']]
    evaluator,vectorizer=load_evaluator(plan,torch.device('cpu'))
    class Guard:
        state=dict(semantic_batches=0)
        def check(self):
            if time.monotonic()>deadline:raise TimeoutError('MotionLab delivery deadline')
    guard=Guard();replays=0;preview_rows=[];training=[];all_passes=[];final_rows=[];fid_checks=[];noise={}
    def inspect(row,case_directory):
        nonlocal replays
        guard.check();mid=row['motion_id'];page=read(public/case_directory/(mid+'.json'))
        assert page['provenance']==row and page['metrics']==row['metrics']
        with np.load(verify(row['source'])) as z:
            motion=z['motion'][0].copy();features=z['normalized_humanml263'][0,:,0].T.copy();native=z['native_motionlab263'].copy()
            assert z['frame_mask'].all();np.testing.assert_array_equal(page['motion'],motion)
        np.testing.assert_allclose(convert_features(native,native_mean,native_std,mdm_mean,mdm_std),features,atol=0,rtol=0)
        with np.load(verify(row['input'])) as z:gt=z['gt'];raw=z['motion']*mdm_std+mdm_mean
        metrics=evaluate_motion(motion,gt,'head');metrics.update(evaluate_sensor_relative(motion,gt,'head'));metrics.update(quality_proxy(motion,np.rint(raw[:,-4:]).astype(bool)))
        for k,v in row['metrics'].items():
            if v is None:assert metrics[k] is None
            else:assert np.isclose(v,metrics[k],atol=1e-10,rtol=1e-10);replays+=1
        key=(row['sampling_seed'],mid)
        if key in noise:assert noise[key]==row['native_noise_seed']
        noise[key]=row['native_noise_seed']
        return features
    for seed in plan['seeds']:
        directory=run/str(seed['seed'])/'artifacts';state=read(run/str(seed['seed'])/'worker_status.json')
        assert state['status']=='completed' and state['updates']==plan['updates'] and state['training_exposures']==plan['updates']*16 and state['frozen_base_verified']
        assert state['validation_examples']==len(plan['checkpoints'])*1140 and state['preview_samples']==len(plan['checkpoints'])*8
        logs=[__import__('json').loads(line) for line in (directory/'updates.jsonl').read_text().splitlines()]
        schedule=[__import__('json').loads(line) for line in verify(seed['schedule']).read_text().splitlines()]
        assert len(logs)==plan['updates']
        for i,log in enumerate(logs):
            group=schedule[i*16:i*16+16];assert log['ids']==[r['motion_id'] for r in group]
            assert log['flow_times']==[flow_timestep(seed['seed'],r['exposure']) for r in group]
        for update in plan['checkpoints']:
            v=read(directory/'validation'/f'{update:04d}.json');assert len(v['rows'])==1140
            for split in ['train','val']:assert v[split]==float(np.mean([r['loss'] for r in v['rows'] if r['split']==split]))
            examples=[next(r for r in plan['examples'] if r['motion_id']==mid) for mid in plan['preview_ids']]
            for arm in ['motionlab_text','motionlab_imu']:
                rows=[read(directory/'preview'/str(update)/f'{arm}-20261112'/(mid+'.json')) for mid in plan['preview_ids']]
                case=Path('previews')/str(seed['seed'])/str(update)/arm;features=[inspect(row,case) for row in rows]
                text,embedding=co_embeddings(evaluator,vectorizer,examples,features,means,guard);matching=np.linalg.norm(text.astype(float)-embedding.astype(float),axis=-1)
                for row,value in zip(rows,matching):
                    preview_rows.append(dict(seed=seed['seed'],evaluation_update=update,**row));page=read(public/case/(row['motion_id']+'.json'))
                    page['metrics']=dict(page['metrics'],matching_score=float(value));write(public/case/(row['motion_id']+'.json'),page)
        training.append(dict(seed=seed['seed'],elapsed_seconds=state['elapsed_seconds'],peak_allocated_bytes=state['peak_allocated_bytes'],updates=state['updates'],exposures=state['training_exposures']))
        if plan['stage']=='formal':
            for path in sorted((directory/'passes').glob('*.json')):
                result=read(path);rows=result['rows'];assert [r['motion_id'] for r in rows]==[r['motion_id'] for r in plan['examples']]
                features=[inspect(row,Path(result['case_directory'])) for row in rows]
                text,embedding=co_embeddings(evaluator,vectorizer,plan['examples'],features,means,guard)
                gt_text,gt=co_embeddings(evaluator,vectorizer,plan['examples'],[np.load(verify(r['input']))['motion'] for r in plan['examples']],means,guard)
                np.testing.assert_allclose(text,gt_text,atol=2e-5,rtol=2e-5);matching,ranks=retrieval_scores(text,embedding,plan['retrieval']['groups'])
                copied=[]
                for i,row in enumerate(rows):
                    metrics=dict(row['metrics'],matching_score=float(matching[i]),**{f'R_precision_top{k}_32candidate':float(ranks[i]<=k) for k in [1,2,3]})
                    value=dict(row,metrics=metrics);copied.append(value);final_rows.append(value)
                    page=read(public/result['case_directory']/(row['motion_id']+'.json'));page['metrics']=metrics;write(public/result['case_directory']/(row['motion_id']+'.json'),page)
                fid,evidence=covariance_support_fid(gt,embedding);metrics=metric_mean([r['metrics'] for r in copied]);metrics['FID_fullbody']=dict(mean=fid,valid_sources=157,total_sources=157)
                div=plan['diversity'];metrics['Diversity_150pairs']=dict(mean=float(np.linalg.norm(embedding[div['first']].astype(float)-embedding[div['second']].astype(float),axis=-1).mean()),valid_sources=157,total_sources=157)
                np.savez_compressed(output/(result['id']+'-embeddings.npz'),text=text,generated=embedding,GT=gt)
                value=dict(result,rows=copied,metrics=metrics);write(output/(result['id']+'.json'),value);all_passes.append({k:v for k,v in value.items() if k!='rows'})
                fid_checks.append(dict(id=result['id'],FID=fid,**evidence))
    if plan['stage']=='probe':assert read(run/str(plan['seeds'][0]['seed'])/'artifacts/native_parity.json')['status']=='passed'
    else:assert len(all_passes)==12 and len(final_rows)==1884 and len(noise)==471
    rows=final_rows if final_rows else preview_rows;fields=['arm','training_seed','sampling_seed','motion_id','updates','evaluation_update']+sorted({k for r in rows for k in r['metrics']})
    with (public/'per_source.csv').open('x',newline='',encoding='utf-8-sig') as stream:
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow(dict(**{k:r.get(k) for k in fields if k not in r['metrics']},**r['metrics']))
    if all_passes:live['passes']=all_passes;live['summary']=aggregate(all_passes);write(public/'live.json',live)
    report=['# MotionLab同基座Text-only／Text＋IMU','',f'阶段：{plan["stage"]}；最终1884条目标中已完整核验{len(final_rows)}条，预览{len(preview_rows)}条；参数／时间／显存见numeric_delivery.json。',
        '', '四来源预览不计算总体FID或R-precision。缺失NaN控制与nativeText-only等价另见probe native_parity.json；有效零token没有被当作缺失。','',*plan['scientific_limits']]
    if all_passes:
        report+=['','| 方法 | 头部相对位置m | 相对速度m/s | Matching | R@1 | FID | 相对jerk |','| --- | --- | --- | --- | --- | --- | --- |']
        for arm,m in live['summary'].items():report.append('| '+arm+' | '+' | '.join(f'{m[k]["mean"]:.6f}' for k in ['observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s','matching_score','R_precision_top1_32candidate','FID_fullbody','observed_relative_jerk_mean_m_s3'])+' |')
    (public/'report.md').write_text('\n'.join(report)+'\n')
    write(output/'numeric_delivery.json',dict(status='passed',plan=artifact(plan_path),training=training,final_predictions=len(final_rows),preview_rows=len(preview_rows),
        metric_replays=replays,noise_groups=len(noise),independent_FID=fid_checks,training_updates_for_audit=0,generator_forwards_for_audit=0,semantic_reviews_added=0))


def observe(plan_path,run,output):
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True);plan=read(plan_path);public=Path(plan['analysis_directory']);deadline=time.monotonic()+1800
    try:
        assert read(run/'queue_status.json')['status']=='completed';analyze(plan_path,run,output,deadline)
        command=['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_motionlab_frontend_v2.cjs'),str(output/'browser')]
        if plan['stage']=='probe':command.append('--probe')
        with (output/'browser.log').open('x') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=900)
        assert read(output/'browser/browser_check.json')['status']=='passed'
        write(output/'observer.json',dict(status='passed',numeric=artifact(output/'numeric_delivery.json'),browser=artifact(output/'browser/browser_check.json')))
        write(public/'completion_delivery.json',dict(status='passed',observer=artifact(output/'observer.json')))
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error));write(output/'observer.json',dict(status='failed',failure=failure));write(public/'completion_delivery.json',dict(status='failed',failure=failure));raise


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['plan','run','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();observe(a.plan.resolve(),a.run.resolve(),a.output.resolve())
