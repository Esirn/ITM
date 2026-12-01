"""Verify second-draw replays and publish the combined human-readable result."""
import argparse
from time import sleep

import numpy as np
import torch

import repeat_forearm_support_draw_20261202 as repeat
from run_arm_text_probe_20261201 import artifact,compact,factorial,prior,read,verify


def publish():
    root=repeat.OUT
    pooled=read(root/'pooled.json')
    plan=read(root/'plan.json')
    first=repeat.first
    primary_audit=read(first.OUT/'audit.json')
    assert primary_audit['features']==87
    verify(primary_audit['summary'])
    pub,_,_,mean,std,_,cal=prior.assets()
    tasks={r['motion_id']:r for r in pub['examples']}
    refs=read(verify(plan['job']['references']))
    seen=set();separate=[]
    names=list(first.MODES)
    for mid in plan['ids']:
        obs=prior.read_item(tasks[mid])
        rec=read(root/'records'/(mid+'.json'))
        view=read(root/'review'/(mid+'.json'))
        assert rec['noise']==refs[mid]['noise'] and rec['input']==tasks[mid]['input']
        assert rec['chosen']==plan['choices'][mid] and view['metrics']==rec['metrics'] and view['caption']==plan['caption']
        np.testing.assert_allclose(view['gt'],obs['gt'],rtol=0,atol=.000051)
        for mode in names:
            ref=rec['features'][mode]
            with np.load(verify(ref)) as z:
                assert (str(z['noise']),str(z['method']),str(z['caption']))==(rec['noise'],mode,plan['caption'])
                motion,values=factorial.study.timing.evaluate(z['normalized'],mean,std,obs,cal)
            np.testing.assert_allclose(view['motions'][mode],motion,atol=.000051,rtol=0)
            values.update(first.priority.metrics.behavioral(motion))
            values['mean_side_rmse']=(values['left_rmse']+values['right_rmse'])/2
            np.testing.assert_allclose([values[k] for k in first.FIELDS],[rec['metrics'][mode][k] for k in first.FIELDS],atol=2e-5,rtol=2e-6)
            seen.add(ref['sha256'])
    for directory in [first.OUT,root]:
        sample=read(directory/'summary.json')
        separate.append(sample['effects']['same_dose_mix'])
    for field in first.FIELDS:
        np.testing.assert_allclose(np.mean([contrast[field]['mean'] for contrast in separate]),
                                   pooled['effects']['same_dose_mix'][field]['mean'],atol=1e-11)
    assert len(seen)==87 and pooled['features']==174 and pooled['draws']==2
    def fmt(effect,mult=1):
        return f"{effect['mean']*mult:+.2f} [{effect['ci95'][0]*mult:+.2f}, {effect['ci95'][1]*mult:+.2f}]"
    pilot=read(verify(plan['support']))['policy']['repeat']['difference']['same_dose_mix']
    report=['# 双前臂 IMU 选档的独立来源复核','',
            '29 个开发来源、两个采样种子、每个来源三档共 174 个新动作。跨卡重放一个先前样本用于比对，未计入样本数。两次采样均复用训练种子 20261012 的模型。','',
            '| 比较范围 | 选档减等比例独立分配 · 双腕重复率（百分点） | 佩戴点 RMSE (m/s²) | 全身 jerk (m/s³) |',
            '| --- | ---: | ---: | ---: |',
            f"| 上一批 32 来源、两次采样 | {fmt(pilot['behavior'],100)} | {fmt(pilot['rmse'])} | {fmt(pilot['jerk'])} |"]
    for label,v in [(str(n),x) for n,x in pooled['per_draw'].items()]+[('本批 29 来源、两次采样',pooled['effects']['same_dose_mix'])]:
        report.append(f"| {label} | {fmt(v['both_repeat'],100)} | {fmt(v['mean_side_rmse'])} | {fmt(v['jerk'])} |")
    report+=['','| 设置 | 双腕重复率 | 左右佩戴点平均 RMSE (m/s²) | 全身 jerk (m/s³) |','| --- | ---: | ---: | ---: |']
    for k,name in [('text','固定弱档 0.25'),('fixed','固定中档 0.5'),('demo','固定强档 1'),('selected','按 IMU 选档'),('same_dose_mix','等比例独立分配')]:
        m=pooled['means'][k]
        report.append(f"| {name} | {m['both_repeat']*100:.1f}% | {m['mean_side_rmse']:.2f} | {m['jerk']:.2f} |")
    report+=['','选档为 22 个弱档、1 个中档、6 个强档。区间按 29 个来源配对重采样，两次采样先在来源内平均；每次重采样重算各档比例。按预设要求，重复率差值区间下界应大于零，佩戴点误差差值区间上界应小于零。本批'+('通过' if pooled['both_gains'] else '未通过')+'该联合判据。仅覆盖合成双前臂和一条反复抬臂指令。','',
             '[两个种子的逐来源回放和均值](http://10.21.22.119:8001/static/forearm-support-replication.html)']
    path=root/'result.md';tmp=path.with_suffix('.tmp');tmp.write_text('\n'.join(report)+'\n');tmp.replace(path)
    compact(root/'audit.json',dict(sources=29,draws=2,features_verified=174,second_draw_recovery=87,
        first_audit=artifact(first.OUT/'audit.json'),pooled=artifact(root/'pooled.json'),report=artifact(path),
        max_abs_cross_gpu_replay=read(root/'replay.json')['max_abs']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');args=p.parse_args()
    torch.set_num_threads(1)
    if args.wait:
        while not ((repeat.OUT/'pooled.json').exists() and (repeat.first.OUT/'audit.json').exists()):
            for d in [repeat.OUT,repeat.first.OUT]:
                card=read(d/'progress.json')
                if card['status']=='stopped':raise RuntimeError(card['error'])
            sleep(4)
    publish()
