#!/usr/bin/env python3
"""Bounded, independent numeric and browser delivery; no training or generation."""
import argparse
from pathlib import Path
import subprocess
import time

import numpy as np
from itm.models.mdm_correction import ROOT, artifact, read, verify
from run_expanded_canonical_training import write
from run_publication_frozen_copy_full import all_results
from publication_frozen_copy_full_metrics import seed_aggregate, retrieval_scores
from publication_head_fid_verification import covariance_support_fid


def analyze(plan_path, run, output, deadline):
    plan=read(plan_path);root=Path(plan['analysis_directory']);live=read(root/'live.json')
    assert live['status']=='completed' and len(live['passes'])==30
    assert read(root/'audit.json')['status']=='passed'
    for a in plan['expected_artifacts']:verify(a)
    results=all_results(plan,run)
    assert len(results)==30 and live['summary']==seed_aggregate(live['passes'])
    index={};replays=0;fid_checks=[]
    for result in results:
        if time.monotonic()>deadline:raise TimeoutError('Numeric delivery deadline')
        signature=(result['arm'],result['training_seed'],result['sampling_seed'])
        assert signature not in index
        index[signature]={r['motion_id']:r for r in result['rows']}
        for row in result['rows']:
            page=read(Path(result['public_root'])/result['case_directory']/(row['motion_id']+'.json'))
            assert page['metrics']==row['metrics'] and page['provenance']==row
            with np.load(verify(row['source'])) as z:
                np.testing.assert_array_equal(page['motion'],z['motion'][0])
            replays+=1
        with np.load(verify(result['embeddings'])) as z:
            np.testing.assert_array_equal(z['ids'],[r['motion_id'] for r in plan['examples']])
            fid,evidence=covariance_support_fid(z['GT'],z['generated'])
            error=abs(fid-result['metrics']['FID_fullbody']['mean'])
            assert error<1e-8
            matching,ranks=retrieval_scores(z['text'],z['generated'],plan['retrieval']['groups'])
            np.testing.assert_allclose(matching,[r['metrics']['matching_score'] for r in result['rows']],atol=1e-12,rtol=1e-12)
            np.testing.assert_array_equal(ranks,[r['metrics']['retrieval_rank_32candidate'] for r in result['rows']])
            for top in (1,2,3):
                assert float(np.mean(ranks<=top))==result['metrics'][f'R_precision_top{top}_32candidate']['mean']
            fid_checks.append(dict(job=result['id'],FID=fid,error=error,**evidence))
    assert replays==4710
    for r in plan['examples']:
        page=read(root/'GT'/(r['motion_id']+'.json'))
        with np.load(verify(r['input'])) as z:
            np.testing.assert_array_equal(page['motion'],z['gt'])
            np.testing.assert_array_equal(page['timestamps'],z['timestamps'])
    keys=sorted(index[('controlnet',plan['training_seeds'][0],plan['sampling_seeds'][0])][plan['examples'][0]['motion_id']]['metrics'])
    paired=[]
    for r in plan['examples']:
        metrics={}
        for key in keys:
            values=[];controlnet=[];frozen_copy=[]
            for seed in plan['training_seeds']:
                within=[];a_seed=[];c_seed=[]
                for sample in plan['sampling_seeds']:
                    a=index[('controlnet',seed,sample)][r['motion_id']]['metrics'][key]
                    c=index[('frozen_copy',seed,sample)][r['motion_id']]['metrics'][key]
                    if a is not None and c is not None:
                        within.append(c-a);a_seed.append(a);c_seed.append(c)
                if within:
                    values.append(float(np.mean(within)));controlnet.append(float(np.mean(a_seed)));frozen_copy.append(float(np.mean(c_seed)))
            metrics[key]=dict(frozen_copy_minus_controlnet=float(np.mean(values)) if values else None,
                controlnet=float(np.mean(controlnet)) if controlnet else None,frozen_copy=float(np.mean(frozen_copy)) if frozen_copy else None,
                per_training_seed=values,valid_training_seeds=len(values))
        paired.append(dict(motion_id=r['motion_id'],source_group_id=r['source_group_id'],
            acceleration_RMS_m_s2=r['acceleration_RMS_m_s2'],orientation_RMS_from_initial_deg=r['orientation_RMS_from_initial_deg'],metrics=metrics))
    rng=np.random.RandomState(20261216);groups={}
    for name,selected in [('all',paired),('low_acceleration',[r for r in paired if r['acceleration_RMS_m_s2']<=plan['subgroups']['low_acceleration_threshold_m_s2']]),
                          ('low_orientation',[r for r in paired if r['orientation_RMS_from_initial_deg']<=plan['subgroups']['low_orientation_threshold_deg']])]:
        metrics={}
        for key in keys:
            values=np.array([r['metrics'][key]['frozen_copy_minus_controlnet'] for r in selected if r['metrics'][key]['frozen_copy_minus_controlnet'] is not None])
            if len(values):
                bootstrap=values[rng.randint(0,len(values),(2000,len(values)))].mean(axis=1)
                metrics[key]=dict(mean_frozen_copy_minus_controlnet=float(values.mean()),valid_sources=len(values),
                    source_bootstrap95CI=np.quantile(bootstrap,[.025,.975]).tolist(),frozen_copy_lower_fraction=float((values<0).mean()))
            else:metrics[key]=dict(mean_frozen_copy_minus_controlnet=None,valid_sources=0,source_bootstrap95CI=None,frozen_copy_lower_fraction=None)
        groups[name]=dict(sources=len(selected),metrics=metrics)
    write(root/'paired_sources.json',paired)
    write(root/'paired_analysis.json',dict(status='completed',difference='Frozen copy minus full ControlNet; negative is lower, metric direction must be respected.',
        groups=groups,uncertainty='2000 paired source bootstraps, seed20261216, after averaging3 repeats and3 training seeds; source uncertainty only. Training-seed SD is separate.',
        causal_claim=False,static_claim=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,9),constrained_layout=True)
    for ax,(key,label) in zip(axes.flat,[('observed_relative_position_mean_m','Head relative position (m)'),
        ('observed_relative_velocity_RMSE_m_s','Head relative velocity (m/s)'),('matching_score','Matching Score'),
        ('observed_relative_jerk_mean_m_s3','Head relative jerk (m/s3)')]):
        x=np.array([r['metrics'][key]['controlnet'] for r in paired]);y=np.array([r['metrics'][key]['frozen_copy'] for r in paired])
        maximum=max(x.max(),y.max())*1.05
        ax.scatter(x,y,s=19,alpha=.65,c='#146f90');ax.plot([0,maximum],[0,maximum],c='#64748b',ls='--')
        ax.set_xlim(0,maximum);ax.set_ylim(0,maximum);ax.set_aspect('equal')
        ax.set_xlabel('Full ControlNet');ax.set_ylabel('Frozen copied layers')
        ax.set_title(label+f' | lower in {int((y<x).sum())}/157 sources')
    fig.suptitle('All157 sources | mean of3 training seeds x3 sampling repeats | lower is better on these four axes')
    for suffix in ('png','pdf'):fig.savefig(root/('paired_sources.'+suffix),dpi=180)
    plt.close(fig)
    states=[read(run/j['id']/'worker_status.json') for j in plan['jobs']]
    elapsed=sum(s['elapsed_seconds'] for s in states);peak=max(s['peak_allocated_bytes'] for s in states)
    sample_times=[row['sampling_elapsed_seconds'] for result in results if result['arm']=='frozen_copy' for row in result['rows']]
    compute=dict(parameter_counts=plan['parameter_counts'],sampling_worker_elapsed_seconds=elapsed,
        samples=1413,seconds_per_sample_including_loading_and_semantics=elapsed/1413,peak_allocated_bytes=peak,
        equal_update_budget_not_equal_FLOPs=True,reused_predictions=3297,
        generation_decode_metric_seconds_per_source_mean=float(np.mean(sample_times)),
        generation_decode_metric_seconds_per_source_min=float(np.min(sample_times)),
        generation_decode_metric_seconds_per_source_max=float(np.max(sample_times)))
    write(root/'compute.json',compute)
    with (root/'report.md').open('a') as stream:
        stream.write('\n## 成对来源与计算开销\n\n每个来源先平均3次采样和3训练种子；paired_analysis.json提供2000次来源自助法区间，训练种子标准差另见summary.json。该区间不代表跨受试者或跨设备泛化。\n\n![全部来源成对对比](paired_sources.png)\n\n')
        stream.write(f'可训练参数：原轻量 {plan["parameter_counts"]["ITM"]:,}；完整ControlNet {plan["parameter_counts"]["ControlNet_adaptation"]:,}；冻结复制层 {plan["parameter_counts"]["Frozen_copy"]:,}。9个新采样worker墙钟合计{elapsed:.2f}秒，含模型加载和语义评价；峰值分配显存{peak/1024**2:.1f}MiB。不将更大模型标为相同计算量。\n')
    write(output/'numeric_delivery.json',dict(status='passed',plan=artifact(plan_path),public_prediction_replays=replays,GT_replays=157,
        independent_FID=fid_checks,paired_source_bootstraps=2000,compute=compute,training_updates=0,generator_forwards=0,semantic_reviews_added=0))


def observe(plan_path,run,output):
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True);plan=read(plan_path);root=Path(plan['analysis_directory'])
    deadline=time.monotonic()+plan['budget']['absolute_seconds']+1800
    write(output/'observer.json',dict(status='waiting',plan=artifact(plan_path),generator_forwards=0,training_updates=0))
    try:
        while time.monotonic()<deadline:
            queue=read(run/'queue_status.json')
            if queue['status']=='failed':raise RuntimeError('Sampling failed: '+queue['failure']['message'])
            if queue['status']=='completed':break
            time.sleep(30)
        else:raise TimeoutError('Completion observer deadline')
        write(output/'observer.json',dict(status='analyzing',plan=artifact(plan_path),generator_forwards=0,training_updates=0))
        analyze(plan_path,run,output,deadline)
        command=['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_frozen_copy_full_frontend.cjs'),str(output/'browser'),'--completed']
        with (output/'browser.log').open('x') as log:
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(660,max(1,deadline-time.monotonic())))
        assert read(output/'browser/browser_check.json')['status']=='passed'
        write(output/'observer.json',dict(status='completed',plan=artifact(plan_path),numeric=artifact(output/'numeric_delivery.json'),
            browser=artifact(output/'browser/browser_check.json'),generator_forwards=0,training_updates=0))
        write(root/'completion_delivery.json',dict(status='passed',observer=artifact(output/'observer.json'),report='report.md'))
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error))
        write(output/'observer.json',dict(status='failed',failure=failure,generator_forwards=0,training_updates=0))
        write(root/'completion_delivery.json',dict(status='failed',failure=failure));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('plan','run','output'):parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args();observe(args.plan.resolve(),args.run.resolve(),args.output.resolve())
