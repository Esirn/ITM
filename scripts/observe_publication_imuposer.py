#!/usr/bin/env python3
"""Pose-only independent FK, metric, training-accounting and frontend delivery."""
import argparse
import csv
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from itm.models.mdm_correction import ROOT,read,verify,artifact,array_sha
from itm.models.publication_imuposer import load_official,pose_metrics,head_features
from run_expanded_canonical_training import write
from run_publication_imuposer import aggregate


def analyze(plan_path,run,output,deadline):
    torch.set_num_threads(2);plan=read(plan_path);public=Path(plan['analysis_directory']);live=read(public/'live.json')
    assert live['status']=='completed' and len(live['passes'])==len(plan['seeds'])
    for a in plan['expected_artifacts']:verify(a)
    assert aggregate(live['passes'])==live['summary']
    _,math,body=load_official(plan['snapshot_directory'],verify(plan['body_asset']),'cpu')
    dataset=read(verify(plan['dataset']));records={r['motion_id']:r for r in dataset['records']}
    predictions=previews=replays=0;max_FK=max_rotation=0.;receipts=[];csv_rows=[]
    def replay(row,directory):
        nonlocal replays,max_FK,max_rotation
        if time.monotonic()>deadline:raise TimeoutError('IMUPoser delivery deadline')
        mid=row['motion_id'];assert row['deterministic'] and not row['GT_translation_used'] and not row['source_shape_used']
        page=read(public/directory/(mid+'.json'));assert page['metrics']==row['metrics'] and page['provenance']==row
        with np.load(verify(row['source'])) as z:
            motion=z['motion'][0].copy();rotation=z['local_rotation'].copy();pose=z['rotation6D'].copy()
            assert z['frame_mask'].all() and np.isfinite(motion).all();np.testing.assert_array_equal(page['motion'],motion)
        with np.load(verify(row['input'])) as z:
            gt=z['gt'].copy();target_rotation=z['canonical_local_rotation'].copy()
            assert array_sha(head_features(z['acceleration'],z['orientation']))==row['input_feature_sha256']
        with torch.inference_mode():
            R=math.r6d_to_rotation_matrix(torch.from_numpy(pose)).reshape(-1,24,3,3)
            expected=body.forward_kinematics(R)[1][:,:22].numpy();expected=expected-expected[:,:1]
        FK=float(np.abs(expected-motion).max());rot=float(np.abs(R.numpy()-rotation).max())
        assert FK<2e-5 and rot<2e-5 and np.abs(motion[:,0]).max()==0
        max_FK=max(max_FK,FK);max_rotation=max(max_rotation,rot)
        metrics=pose_metrics(motion,gt,rotation,target_rotation)
        for k,v in metrics.items():
            if v is None:assert row['metrics'][k] is None
            else:assert np.isclose(v,row['metrics'][k],atol=1e-12,rtol=1e-12);replays+=1
        return metrics
    for seed in plan['seeds']:
        directory=run/str(seed['seed'])/'artifacts';state=read(run/str(seed['seed'])/'worker_status.json')
        assert state['status']=='completed' and state['updates']==plan['updates'] and state['training_exposures']==plan['updates']*16
        assert state['validation_predictions']==len(plan['checkpoints'])*285
        assert state['preview_predictions']==len(plan['checkpoints'])*4 and state['final_predictions']==157
        schedule=[__import__('json').loads(line) for line in verify(seed['schedule']).read_text().splitlines()]
        logs=[__import__('json').loads(line) for line in (directory/'updates.jsonl').read_text().splitlines()]
        assert len(logs)==plan['updates']
        for i,row in enumerate(logs):
            assert row['update']==i+1 and row['ids']==[r['motion_id'] for r in schedule[i*16:i*16+16]]
            assert np.isfinite([row['loss'],row['pose_mse'],row['joint_mse'],row['gradient_norm']]).all()
            assert np.isclose(row['loss'],row['pose_mse']+row['joint_mse'],atol=1e-6,rtol=1e-6)
        points=[p for p in live['training_points'] if p['seed']==seed['seed']]
        assert [p['update'] for p in points]==plan['checkpoints']
        for point in points:
            validation=read(directory/'validation'/f'{point["update"]:04d}.json')
            assert [r['motion_id'] for r in validation['rows']]==plan['validation_ids']
            for split in ('train','val'):
                value=float(np.mean([r['loss'] for r in validation['rows'] if r['split']==split]))
                assert value==validation[split]==point['validation']['imuposer'][split]
            for mid in plan['preview_ids']:
                row=read(directory/'preview'/str(point['update'])/(mid+'.json'))
                replay(row,Path('previews')/str(seed['seed'])/str(point['update']));previews+=1
        result=read(directory/'pass.json');assert [r['motion_id'] for r in result['rows']]==[r['motion_id'] for r in plan['examples']]
        for row in result['rows']:
            metrics=replay(row,Path(result['case_directory']));predictions+=1
            csv_rows.append(dict(arm='imuposer',training_seed=seed['seed'],sampling_seed=0,motion_id=row['motion_id'],**metrics))
        receipts.append(dict(seed=seed['seed'],updates=state['updates'],head_exposures=state['training_exposures'],
            elapsed_seconds=state['elapsed_seconds'],peak_allocated_bytes=state['peak_allocated_bytes'],
            final_checkpoint=artifact(directory/'checkpoints'/f'{plan["updates"]:04d}.pt')))
    assert predictions==plan['budget']['final_predictions'] and previews==plan['budget']['preview_predictions']
    fields=['arm','training_seed','sampling_seed','motion_id']+sorted(csv_rows[0].keys()-{'arm','training_seed','sampling_seed','motion_id'})
    with (public/'per_source.csv').open('x',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(csv_rows)
    keys=['observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s','root_relative_MPJPE_m','observed_relative_jerk_mean_m_s3','local_rotation_mean_error_deg']
    report=['# 官方IMUPoser head架构适配：根相对评价','',f'阶段{plan["stage"]}，{len(plan["seeds"])}训练种子，每种子{plan["updates"]}更新，{predictions}条确定性最终输出；参数{plan["parameters"]:,}。',
        '', '| 方法 | '+' | '.join(keys)+' |','| --- | '+' | '.join(['---']*len(keys))+' |']
    summary=dict(live['reference_summary'],**live['summary'])
    for arm,metrics in summary.items():report.append('| '+arm+' | '+' | '.join(f'{metrics[k]["mean"]:.6f}' if metrics.get(k,{}).get('mean') is not None else '不适用／未计算' for k in keys)+' |')
    report+=['',plan['adaptation'],'',plan['shape_policy'],'',*plan['scientific_limits'],
        '', '未输出根平移，世界头部／全身误差、轨迹、接触、地面、Matching／FID不通过补GT根生成。预览只是实现／训练诊断，正式验证仍非test。']
    (public/'report.md').write_text('\n'.join(report)+'\n')
    audit=dict(status='passed',final_predictions=predictions,preview_predictions=previews,scalar_metric_replays=replays,
        independent_mean_shape_FK_max_abs_m=max_FK,independent6D_rotation_max_abs=max_rotation,
        receipts=receipts,CSV=artifact(public/'per_source.csv'),snapshot=plan['snapshot'],body_asset=plan['body_asset'],
        root_translation_filled=False,source_shape_used=False,training_updates_for_audit=0,model_forwards_for_audit=0,semantic_reviews_added=0)
    write(output/'numeric_delivery.json',audit);print({k:audit[k] for k in ['status','final_predictions','preview_predictions','scalar_metric_replays','independent_mean_shape_FK_max_abs_m']},flush=True)


def observe(plan_path,run,output):
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True);plan=read(plan_path);public=Path(plan['analysis_directory']);deadline=time.monotonic()+1800
    try:
        assert read(run/'queue_status.json')['status']=='completed'
        analyze(plan_path,run,output,deadline)
        command=['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_imuposer_frontend.cjs'),str(output/'browser')]
        if plan['stage']=='probe':command.append('--probe')
        with (output/'browser.log').open('x') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(900,max(1,deadline-time.monotonic())))
        assert read(output/'browser/browser_check.json')['status']=='passed'
        write(output/'observer.json',dict(status='passed',numeric=artifact(output/'numeric_delivery.json'),browser=artifact(output/'browser/browser_check.json')))
        write(public/'completion_delivery.json',dict(status='passed',observer=artifact(output/'observer.json')))
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error));write(output/'observer.json',dict(status='failed',failure=failure))
        write(public/'completion_delivery.json',dict(status='failed',failure=failure));raise


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('plan','run','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();observe(a.plan.resolve(),a.run.resolve(),a.output.resolve())
