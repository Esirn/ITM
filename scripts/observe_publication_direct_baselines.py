#!/usr/bin/env python3
"""Independent deterministic-baseline delivery and browser observer."""
import argparse
from pathlib import Path
import subprocess
import time
import numpy as np
from itm.models.mdm_correction import ROOT,read,verify,artifact
from itm.metrics.canonical_b0 import evaluate_motion
from itm.metrics.sensor_relative import evaluate_sensor_relative
from analyze_head_condition_contribution import quality_proxy
from publication_head_fid_verification import covariance_support_fid
from publication_head_full_metrics import retrieval_scores
from run_expanded_canonical_training import write
from run_publication_direct_baselines import aggregate,ARMS


def analyze(plan_path,run,output,deadline):
    plan=read(plan_path);public=Path(plan['analysis_directory']);live=read(public/'live.json')
    assert live['status']=='completed' and len(live['passes'])==21+2*len(plan['seeds'])
    for a in plan['expected_artifacts']:verify(a)
    assert aggregate(live['passes'])==live['summary']
    dataset=read(verify(plan['dataset']));records={r['motion_id']:r for r in dataset['records']}
    mean,std=[np.load(verify(dataset[k])) for k in ('motion_mean','motion_std')]
    data={}
    for mid,r in records.items():
        with np.load(verify(r['input'])) as z:data[mid]=(z['gt'].copy(),np.rint((z['motion']*std+mean)[:,-4:]).astype(bool))
    replay=0;predictions=0;fid_checks=[];timing=[];training_receipts=[]
    for seed in plan['seeds']:
        directory=run/str(seed['seed'])/'artifacts';state=read(run/str(seed['seed'])/'worker_status.json')
        assert state['status']=='completed' and state['updates']=={a:plan['updates'] for a in ARMS}
        schedule=[__import__('json').loads(line) for line in verify(seed['schedule']).read_text().splitlines()]
        logs=[__import__('json').loads(line) for line in (directory/'updates.jsonl').read_text().splitlines()]
        assert len(logs)==plan['updates']
        for i,row in enumerate(logs):assert row['update']==i+1 and row['ids']==[r['motion_id'] for r in schedule[i*16:i*16+16]]
        training_receipts.append(dict(seed=seed['seed'],updates_per_model=len(logs),head_exposures_per_model=len(logs)*16,
            elapsed_seconds=state['elapsed_seconds'],peak_allocated_bytes=state['peak_allocated_bytes']))
        for arm in ARMS:
            result=read(directory/(arm+'-pass.json'));assert len(result['rows'])==157 and result['deterministic']
            assert result['sampling_seed']==0
            for row in result['rows']:
                if time.monotonic()>deadline:raise TimeoutError('Direct delivery deadline')
                page=read(public/result['case_directory']/(row['motion_id']+'.json'))
                assert page['metrics']==row['metrics'] and page['provenance']==row
                with np.load(verify(row['source'])) as z:motion=z['motion'][0].copy();np.testing.assert_array_equal(page['motion'],motion)
                gt,contact=data[row['motion_id']];metrics=evaluate_motion(motion,gt,'head');metrics.update(evaluate_sensor_relative(motion,gt,'head'));metrics.update(quality_proxy(motion,contact))
                for k,v in metrics.items():
                    if k not in row['metrics']:continue
                    if v is None:assert row['metrics'][k] is None
                    elif isinstance(v,(int,float)):assert row['metrics'][k]==v;replay+=1
                predictions+=1;timing.append(row['forward_seconds'])
            with np.load(verify(result['embeddings'])) as z:
                value,evidence=covariance_support_fid(z['GT'],z['generated']);error=abs(value-result['metrics']['FID_fullbody']['mean']);assert error<1e-8
                scores,ranks=retrieval_scores(z['text'],z['generated'],plan['retrieval']['groups'])
                np.testing.assert_allclose(scores,[r['metrics']['matching_score'] for r in result['rows']],atol=1e-12,rtol=1e-12)
                np.testing.assert_array_equal(ranks,[r['metrics']['retrieval_rank_32candidate'] for r in result['rows']])
                fid_checks.append(dict(seed=seed['seed'],arm=arm,error=error,**evidence))
        points=[p for p in live['training_points'] if p['seed']==seed['seed']]
        assert [p['update'] for p in points]==plan['checkpoints']
        for point in points:
            for arm in ARMS:
                validation=read(directory/'validation'/arm/f'{point["update"]:04d}.json')
                assert len(validation['rows'])==285 and [r['motion_id'] for r in validation['rows']]==plan['validation_ids']
                for split in ('train','val'):
                    assert validation[split]==float(np.mean([r['mse'] for r in validation['rows'] if r['split']==split]))
                    assert validation[split]==point['validation'][arm][split]
    assert predictions==plan['budget']['final_predictions']
    # Every saved preview is bound to its public motion and the originating input.
    preview_replays=0
    for seed in plan['seeds']:
        directory=run/str(seed['seed'])/'artifacts/preview'
        for path in directory.rglob('*.npz'):
            row=read(path.with_suffix('.json'));arm=row['arm'];update=int(path.parent.name);mid=row['motion_id']
            page=read(public/'previews'/str(seed['seed'])/str(update)/arm/(mid+'.json'))
            assert row['input']==records[mid]['input'] and page['provenance']==row
            with np.load(verify(row['source'])) as z:np.testing.assert_array_equal(page['motion'],z['motion'][0])
            preview_replays+=1
    assert preview_replays==len(plan['seeds'])*(len(plan['checkpoints'])-1)*8
    analysis=dict(status='passed',summary=live['summary'],training_receipts=training_receipts,preview_motion_replays=preview_replays,
        final_prediction_replays=predictions,control_quality_scalar_replays=replay,independent_FID=fid_checks,
        deterministic_predictions_per_source=1,stochastic_repeats_fabricated=0,parameter_counts=plan['parameter_counts'],
        mean_forward_decode_metric_seconds=float(np.mean(timing)),model_forwards=0,training_updates=0,formal_test=False)
    write(output/'audit.json',analysis);write(public/'direct_analysis.json',analysis)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    arms=['MDM','absolute','controlnet',*ARMS]
    for ax,(key,label) in zip(axes.flat,[('observed_relative_position_mean_m','Head relative position (m)'),('matching_score','Matching'),('FID_fullbody','Full-body FID'),('observed_relative_jerk_mean_m_s3','Head relative jerk (m/s3)')]):
        values=[live['summary'][a][key]['mean'] for a in arms];errors=[live['summary'][a][key]['training_seed_std'] or 0 for a in arms]
        ax.bar(range(5),values,yerr=errors,color=['#7a56a8','#146f90','#a85526','#dc2626','#15803d'])
        ax.set_xticks(range(5),['MDM','ITM','ControlNet','Text+IMU','IMU-only'],rotation=20);ax.set_title(label+' (lower is better)')
    fig.suptitle('All157 development val | training-seed SD | deterministic regressors: one prediction per source')
    for suffix in ('png','pdf'):fig.savefig(public/('summary_comparison.'+suffix),dpi=160)
    plt.close(fig)
    keys=['observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s','matching_score','R_precision_top1_32candidate','FID_fullbody','observed_relative_jerk_mean_m_s3']
    lines=['# 共同157val：直接回归基线','', '正式模型各8000更新，三训练种子；实现核验64更新仅作实现诊断。直接回归每模型每来源一次，不复制为多次采样。',
        '', '| 方法 | '+' | '.join(keys)+' |','| --- | '+' | '.join(['---']*len(keys))+' |']
    for arm in arms:lines.append('| '+arm+' | '+' | '.join(f'{live["summary"][arm][k]["mean"]:.6f}' for k in keys)+' |')
    lines+=['',*plan['scientific_limits'],'','![共同指标](summary_comparison.png)']
    (public/'report.md').write_text('\n'.join(lines)+'\n')
    live=read(public/'live.json');live.update(report='report.md');write(public/'live.json',live)


def observe(plan_path,run,output):
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True);plan=read(plan_path);public=Path(plan['analysis_directory']);deadline=time.monotonic()+plan['budget']['absolute_seconds']+1200
    write(output/'observer.json',dict(status='waiting',plan=artifact(plan_path),model_forwards=0))
    try:
        while time.monotonic()<deadline:
            queue=read(run/'queue_status.json')
            if queue['status']=='failed':raise RuntimeError(str(queue['failure']))
            if queue['status']=='completed':break
            time.sleep(10)
        else:raise TimeoutError('Direct observer deadline')
        analyze(plan_path,run,output,deadline)
        command=['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_direct_frontend.cjs'),str(output/'browser'),'--completed']
        if plan['stage']=='probe':command.append('--probe')
        with (output/'browser.log').open('x') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(660,max(1,deadline-time.monotonic())))
        assert read(output/'browser/browser_check.json')['status']=='passed'
        write(output/'observer.json',dict(status='completed',plan=artifact(plan_path),audit=artifact(output/'audit.json'),browser=artifact(output/'browser/browser_check.json'),model_forwards=0))
        write(public/'completion_delivery.json',dict(status='passed',observer=artifact(output/'observer.json')))
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error));write(output/'observer.json',dict(status='failed',failure=failure,model_forwards=0));write(public/'completion_delivery.json',dict(status='failed',failure=failure));raise


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('plan','run','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();observe(a.plan.resolve(),a.run.resolve(),a.output.resolve())
