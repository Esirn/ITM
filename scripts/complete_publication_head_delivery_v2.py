#!/usr/bin/env python3
"""Fresh v2 CPU delivery repair: covariance-support FID verification, no new inference."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from publication_head_fid_verification import covariance_support_fid
from scipy.linalg import sqrtm

from itm.models.mdm_correction import ROOT, artifact, read, verify
from run_expanded_canonical_training import write
from publication_head_full_metrics import fid_low_rank


def analyze(plan_path,run,output,deadline):
    plan=read(plan_path);root=Path(plan['analysis_directory']);live=read(root/'live.json')
    assert live['status']=='completed' and read(root/'audit.json')['status']=='passed' and len(live['passes'])==21
    rows={};public_replays=0;case_index={r['motion_id']:r for r in plan['examples']}
    for job in plan['jobs']:
        if time.monotonic()>deadline:raise TimeoutError('Completion analysis deadline')
        result=read(run/job['id']/'artifacts/pass.json')
        rows[(job['arm'],job['training_seed'],job['sampling_seed'])]={r['motion_id']:r for r in result['rows']}
        for row in result['rows']:
            public=read(root/result['case_directory']/(row['motion_id']+'.json'))
            assert public['metrics']==row['metrics'] and public['provenance']==row
            with np.load(verify(row['source'])) as z:
                np.testing.assert_array_equal(np.asarray(public['motion']),z['motion'][0])
            public_replays+=1
    for r in plan['examples']:
        gt=read(root/'GT'/(r['motion_id']+'.json'))
        with np.load(verify(r['input'])) as z:
            np.testing.assert_array_equal(gt['motion'],z['gt']);np.testing.assert_array_equal(gt['timestamps'],z['timestamps'])
    paired=[];keys=sorted(next(iter(rows.values()))[plan['examples'][0]['motion_id']]['metrics'])
    for r in plan['examples']:
        metrics={}
        for key in keys:
            differences=[]
            for seed in plan['training_seeds']:
                within=[]
                for sample in plan['sampling_seeds']:
                    a=rows[('absolute',seed,sample)][r['motion_id']]['metrics'][key]
                    d=rows[('delta',seed,sample)][r['motion_id']]['metrics'][key]
                    if a is not None and d is not None:within.append(d-a)
                if within:differences.append(float(np.mean(within)))
            metrics[key]=dict(delta_minus_absolute=float(np.mean(differences)) if differences else None,
                per_training_seed=differences,valid_training_seeds=len(differences))
        paired.append(dict(motion_id=r['motion_id'],source_group_id=r['source_group_id'],
            acceleration_RMS_m_s2=r['acceleration_RMS_m_s2'],orientation_RMS_from_initial_deg=r['orientation_RMS_from_initial_deg'],
            normalized_reference_distance_RMS=r['normalized_reference_distance_RMS'],metrics=metrics))
    rng=np.random.RandomState(20261214);summary={};subgroups={}
    for name,selected in [('all',paired),('low_acceleration',[r for r in paired if r['acceleration_RMS_m_s2']<=plan['subgroups']['low_acceleration_threshold_m_s2']]),
            ('low_orientation',[r for r in paired if r['orientation_RMS_from_initial_deg']<=plan['subgroups']['low_orientation_threshold_deg']])]:
        metrics={}
        for key in keys:
            values=np.array([r['metrics'][key]['delta_minus_absolute'] for r in selected if r['metrics'][key]['delta_minus_absolute'] is not None])
            if len(values):
                bootstrap=values[rng.randint(0,len(values),(2000,len(values)))].mean(axis=1)
                metrics[key]=dict(mean_delta_minus_absolute=float(values.mean()),source_bootstrap95CI=np.quantile(bootstrap,[.025,.975]).tolist(),valid_sources=len(values),
                    delta_lower_fraction=float((values<0).mean()))
            else:metrics[key]=dict(mean_delta_minus_absolute=None,source_bootstrap95CI=None,valid_sources=0,delta_lower_fraction=None)
        subgroups[name]=dict(sources=len(selected),metrics=metrics)
    write(root/'paired_sources.json',paired)
    write(root/'paired_analysis.json',dict(status='completed',difference='delta minus absolute; negative favours delta for lower-is-better errors/Matching, positive favours delta for R-precision.',
        groups=subgroups,subgroup_thresholds=plan['subgroups'],
        uncertainty='2000 paired source bootstraps after averaging3 sampling repeats and3 training seeds; captures source uncertainty only. Training-seed SD separately reported.',
        causal_claim=False,static_claim=False,low_acceleration_does_not_determine_velocity=True))
    with np.load(verify(read(run/plan['jobs'][0]['id']/'artifacts/pass.json')['embeddings'])) as z:
        a,b=z['GT'].astype(np.float64),z['generated'].astype(np.float64)
    reference,support_check=covariance_support_fid(a,b)
    ca,cb=np.cov(a,rowvar=False),np.cov(b,rowvar=False)
    root_cov=sqrtm(ca@cb)
    imaginary=float(np.abs(root_cov.imag).max()) if np.iscomplexobj(root_cov) else 0.
    legacy_reference=float(np.square(a.mean(0)-b.mean(0)).sum()+np.trace(ca+cb-2*root_cov.real))
    direct=fid_low_rank(a,b);error=abs(reference-direct)
    if error>1e-8:raise ValueError('Independent covariance-support FID check failed')
    checks=[]
    for job in plan['jobs']:
        with np.load(verify(read(run/job['id']/'artifacts/pass.json')['embeddings'])) as z:
            value,evidence=covariance_support_fid(z['GT'],z['generated'])
            discrepancy=abs(value-fid_low_rank(z['GT'],z['generated']))
            if discrepancy>1e-8:raise ValueError('Full matrix independent FID check failed')
            checks.append(dict(job=job['id'],covariance_support_FID=value,error=discrepancy,**evidence))
    write(output/'independent_fid_verification.json',dict(status='passed',method='Independent512-dimensional covariance eigendecomposition on its numerical support, singular values of covariance square-root product.',
        legacy_scipy_nonsymmetric_FID=legacy_reference,published_FID=direct,legacy_error=abs(legacy_reference-direct),
        legacy_sqrtm_max_imaginary=imaginary,strict_error_bound=1e-8,all21=checks,published_scores_changed=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    metrics=[('observed_relative_position_mean_m','Head relative position (m)'),('head_or_wrists_position_joint_proxy_m','Head world position (m)'),
        ('matching_score','Matching Score'),('observed_relative_jerk_mean_m_s3','Head relative jerk (m/s3)')]
    for ax,(key,label) in zip(axes.flat,metrics):
        x=np.array([r['acceleration_RMS_m_s2'] for r in paired]);y=np.array([r['metrics'][key]['delta_minus_absolute'] for r in paired])
        ax.scatter(x,y,s=17,alpha=.65,c='#146f90');ax.axhline(0,color='#475569',lw=.9)
        ax.axvline(plan['subgroups']['low_acceleration_threshold_m_s2'],color='#c76b13',ls='--',label='Predeclared bottom quartile')
        ax.set_xlabel('Observed head acceleration RMS (m/s2)');ax.set_ylabel('Delta minus absolute');ax.set_title(label);ax.legend(fontsize=8)
    fig.suptitle('All157 validation sources | mean of3 training seeds x3 sampling repeats | no causal claim')
    fig.savefig(root/'paired_acceleration.png',dpi=180);fig.savefig(root/'paired_acceleration.pdf');plt.close(fig)
    with (root/'report.md').open('a') as stream:
        stream.write('\n## 输入强度分层与逐来源成对差异\n\n所有157来源的每种方法先平均三采样重复及三训练种子，再计算差分减绝对。低加速度与小朝向变化的来源阈值在采样前冻结；低加速度不证明静止，也不能确定速度。paired_analysis.json报告2000次来源自助法区间，训练种子变动另见summary.json。\n\n![输入强度与成对差异](paired_acceleration.png)\n\n本轮只决定差分是否作为后续候选保留，不证明所有强基线、正式test或真实设备条件下的优越性。\n')
    write(output/'delivery_audit.json',dict(status='passed',public_motion_and_metric_replays=public_replays,GT_replays=157,independent_FID_error=error,
        FID_verification=artifact(output/'independent_fid_verification.json'),
        independent_FID_sqrtm_max_imaginary=imaginary,source_bootstraps=2000,model_forwards=0,training_updates=0,semantic_reviews_added=0,
        paired_analysis=artifact(root/'paired_analysis.json'),figure=artifact(root/'paired_acceleration.png')))


def observe(plan_path,run,output):
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True);plan=read(plan_path);deadline=time.monotonic()+900
    root=Path(plan['analysis_directory']);write(output/'observer.json',dict(status='waiting',plan=artifact(plan_path),training_updates=0,sampling_calls=0))
    try:
        while time.monotonic()<deadline:
            state=read(run/'queue_status.json')
            if state['status']=='failed':raise RuntimeError('Sampling queue failed: '+state['failure']['message'])
            if state['status']=='completed':break
            time.sleep(30)
        else:raise TimeoutError('Completion observer deadline')
        write(output/'observer.json',dict(status='analyzing',plan=artifact(plan_path),training_updates=0,sampling_calls=0))
        analyze(plan_path,run,output,deadline)
        command=['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_head_full_frontend.cjs'),str(output/'browser'),'--completed']
        with (output/'browser.log').open('x') as log:
            subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(660,max(1,deadline-time.monotonic())))
        assert read(output/'browser/browser_check.json')['status']=='passed'
        write(output/'observer.json',dict(status='completed',plan=artifact(plan_path),delivery=artifact(output/'delivery_audit.json'),
            browser=artifact(output/'browser/browser_check.json'),training_updates=0,sampling_calls=0,decision='awaiting_user',
            reminder=plan['retention_decision']['completion_message']))
        write(root/'completion_delivery.json',dict(status='passed',observer=artifact(output/'observer.json'),decision='awaiting_user',reminder=plan['retention_decision']['completion_message']))
        print(plan['retention_decision']['completion_message'],flush=True)
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error));write(output/'observer.json',dict(status='failed',failure=failure,training_updates=0,sampling_calls=0))
        write(root/'completion_delivery.json',dict(status='failed',failure=failure,decision='awaiting_user'));raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('plan','run','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();observe(a.plan.resolve(),a.run.resolve(),a.output.resolve())
