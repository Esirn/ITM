#!/usr/bin/env python3
"""Bounded CPU delivery observer for the already authorized condition queue."""
import argparse
from pathlib import Path
import subprocess
import time
import numpy as np
from itm.models.mdm_correction import ROOT,read,verify,artifact,array_sha
from run_expanded_canonical_training import write
from publication_condition_metrics import aggregate_conditions
from publication_head_fid_verification import covariance_support_fid


def observe(plan_path,run,output):
    if output.exists():raise FileExistsError(output)
    output.mkdir(parents=True);plan=read(plan_path);root=Path(plan['analysis_directory']);deadline=time.monotonic()+plan['budget']['absolute_seconds']+1800
    write(output/'observer.json',dict(status='waiting',plan=artifact(plan_path),generator_forwards=0,training_updates=0))
    try:
        while time.monotonic()<deadline:
            queue=read(run/'queue_status.json')
            if queue['status']=='failed':raise RuntimeError('Condition queue failed: '+queue['failure']['message'])
            if queue['status']=='completed':break
            time.sleep(30)
        else:raise TimeoutError('Condition observer deadline')
        write(output/'observer.json',dict(status='analyzing',plan=artifact(plan_path),generator_forwards=0,training_updates=0))
        data={}
        for r in plan['examples']:
            with np.load(verify(r['input'])) as z:data[r['motion_id']]=dict(imu=z['imu'].copy(),timestamps=z['timestamps'].copy())
        predictions=0;fid_checks=[]
        for job in plan['jobs']:
            if time.monotonic()>deadline:raise TimeoutError('Condition delivery deadline')
            result=read(run/job['id']/'artifacts/pass.json')
            for row in result['rows']:
                mid=row['motion_id'];page=read(root/result['case_directory']/(mid+'.json'))
                assert page['metrics']==row['metrics'] and page['provenance']==row
                with np.load(verify(row['source'])) as z:np.testing.assert_array_equal(page['motion'],z['motion'][0])
                expected=plan['donors'][mid] if job['condition']=='imu_mismatch' else mid
                assert row['conditioning']['imu_head_sha256']==array_sha(data[expected]['imu'][:,4])
                assert row['conditioning']['text_present']==(job['condition']!='text_off')
                if job['condition']=='imu_mismatch':
                    assert row['donor_id']==expected and row['conditioning']['imu_head_sha256']!=row['conditioning']['target_IMU_sha256']
                    np.testing.assert_array_equal(data[mid]['timestamps'],data[expected]['timestamps'])
                predictions+=1
            with np.load(verify(result['embeddings'])) as z:
                fid,evidence=covariance_support_fid(z['GT'],z['generated']);error=abs(fid-result['metrics']['FID_fullbody']['mean'])
                if error>1e-8:raise ValueError('Independent condition FID verification failed')
                fid_checks.append(dict(job=job['id'],error=error,**evidence))
        assert predictions==2340
        live=read(root/'live.json');assert live['summary']==aggregate_conditions(live['passes'])
        keys=['observed_relative_position_mean_m','head_or_wrists_position_joint_proxy_m','observed_relative_velocity_RMSE_m_s','matching_score','R_precision_top1_32candidate','FID_fullbody']
        report=['# 绝对编码条件贡献：共同103来源','', '主方法绝对编码；差分保留候选。本步没有训练。text-off全部157来源，错配103来源，四条件共同表全部使用同一103来源。',
            '', '| 条件 | '+' | '.join(keys)+' |','| --- | '+' | '.join(['---']*len(keys))+' |']
        for condition,metrics in live['summary'].items():report.append('| '+condition+' | '+' | '.join(f'{metrics[k]["mean"]:.6f}' if metrics.get(k,{}).get('mean') is not None else '未计算' for k in keys)+' |')
        report+=['', '每条件在103来源内平均，然后平均3采样重复，再汇总3训练种子；IMU-off是同冻结基座的3次采样，不是3训练种子。',
            '', 'IMU错配采用独立同长度供体，只替换head槽，不裁剪或拉伸。54个无同长供体的来源保留为缺口；不把其输出混入共同FID。',
            '', 'Text-off对原始caption评分用于衡量目标语义损失。负对照的GT误差与供体误差作诊断，不以冲突条件的低分否定正常配对方法。',
            '', *plan['scientific_limits']]
        (root/'report.md').write_text('\n'.join(report)+'\n')
        write(output/'numeric_delivery.json',dict(status='passed',public_motion_and_metric_replays=predictions,independent_FID=fid_checks,
            plan=artifact(plan_path),audit=artifact(root/'audit.json'),generator_forwards=0,training_updates=0))
        command=['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_conditions_frontend.cjs'),str(output/'browser'),'--completed']
        with (output/'browser.log').open('x') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(660,max(1,deadline-time.monotonic())))
        assert read(output/'browser/browser_check.json')['status']=='passed'
        write(output/'observer.json',dict(status='completed',plan=artifact(plan_path),numeric=artifact(output/'numeric_delivery.json'),browser=artifact(output/'browser/browser_check.json'),generator_forwards=0,training_updates=0))
        write(root/'completion_delivery.json',dict(status='passed',observer=artifact(output/'observer.json'),report='report.md'))
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error));write(output/'observer.json',dict(status='failed',failure=failure,generator_forwards=0,training_updates=0))
        write(root/'completion_delivery.json',dict(status='failed',failure=failure));raise


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('plan','run','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();observe(a.plan.resolve(),a.run.resolve(),a.output.resolve())
