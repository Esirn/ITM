#!/usr/bin/env python3
"""Balanced descriptive checkpoint of the interrupted queue; no model calls."""
from pathlib import Path
import numpy as np
from itm.models.mdm_correction import ROOT, artifact, read
from run_expanded_canonical_training import write
from publication_multimodality_metrics import bootstrap_means

import argparse
PHASE='first'
OLD=ROOT/'outputs/itm_rework/analysis/publication-robustness-recovery-20261021-v3'
OUT=None
PLAN=ROOT/'docs/itm_rework/protocol/publication_robustness_recovery_20261021_v3/plan.json'
KEYS=['observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s','matching_score',
    'R_precision_top1_32candidate','jerk_absolute_m_s3','floor_penetration_mean_proxy_m','GT_contact_horizontal_speed_proxy_m_s','GT_contact_coverage']


def main():
    if OUT.exists():raise FileExistsError(OUT)
    plan=read(PLAN);selected=[];passes=[]
    for p in sorted((OLD/'passes').glob('*.json')):
        d=read(p)
        if d['sampling_seed'] not in ([20261112,20261113,20261114] if PHASE=='full' else [20261112,20261113]):continue
        if d['arm']!='MDM' and d['training_seed'] not in [20261012,20261013,20261014]:continue
        selected.extend(d['rows']);passes.append(artifact(p))
    assert len(selected)==(2688 if PHASE=='full' else 1792)
    sources=[];summary=[];effects={}
    for arm in ['MDM','absolute','controlnet']:
        for variant in ['clean','acc_noise','mount_rotation','middle_gap']:
            group=[r for r in selected if r['arm']==arm and r['variant']==variant]
            assert len(group)==(32 if arm=='MDM' else 96)*(3 if PHASE=='full' else 2)
            for e in plan['examples']:
                rows=[r for r in group if r['motion_id']==e['motion_id']]
                scores={k:float(np.mean([r['metrics'][k] for r in rows if r['metrics'][k] is not None]))
                    if any(r['metrics'][k] is not None for r in rows) else None for k in KEYS}
                sources.append(dict(arm=arm,variant=variant,motion_id=e['motion_id'],caption=e['caption'],metrics=scores))
            summary.append(dict(arm=arm,variant=variant,outputs=len(group),sources=32,
                metrics={k:float(np.mean([r['metrics'][k] for r in group if r['metrics'][k] is not None])) for k in KEYS}))
    for arm in ['absolute','controlnet']:
        clean={r['motion_id']:r for r in sources if r['arm']==arm and r['variant']=='clean'}
        for v in ['acc_noise','mount_rotation','middle_gap']:
            pert=[r for r in sources if r['arm']==arm and r['variant']==v]
            effects[arm+'/'+v]={}
            for k in KEYS:
                diff=[r['metrics'][k]-clean[r['motion_id']]['metrics'][k] for r in pert
                    if r['metrics'][k] is not None and clean[r['motion_id']]['metrics'][k] is not None]
                effects[arm+'/'+v][k]=dict(mean_difference=float(np.mean(diff)),source_bootstrap95CI=bootstrap_means(diff,seed=20261021),sources=len(diff))
    OUT.mkdir()
    data=dict(status='complete_numeric_export' if PHASE=='full' else 'balanced_first_two_sampling_repeats',sources=32,training_seeds=[20261012,20261013,20261014],sampling_seeds=[20261112,20261113,20261114] if PHASE=='full' else [20261112,20261113],
        full_plan_training_seeds=3,full_plan_sampling_seeds=3,context_rows=len(selected),unique_MDM_outputs=32*(3 if PHASE=='full' else 2),
        summary=summary,per_source=sources,paired_degradation=effects,passes=passes,plan=artifact(PLAN),
        interruption_audit=read(PLAN)['interruption_audit'],
        model_calls=0,semantic_review='pending',formal_test=False,
        scope='All3 predeclared training seeds and first2 sampling repeats, fully crossed; final3x3 if phase=full. No performance selection. Source-averaged paired changes bootstrap32 sources. MDM reused across four condition contexts.')
    write(OUT/'results.json',data)
    (OUT/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>扰动结果与来源退化</title><style>body{font:15px/1.6 system-ui;color:#193247;max-width:1450px;margin:24px auto;padding:0 18px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:7px;border:1px solid #d7e1e8}select{padding:6px}svg{width:100%;max-width:900px;background:#f5f8fa}section{overflow:auto;margin:25px 0}</style><a href="/">首页</a> · <a href="/static/robustness-recovery-v3-review.html">全部来源动画、头部轨迹、误差和输入信号</a> · <a href="results.json">全部阶段指标与逐来源退化JSON</a><h1>扰动结果：32来源，3训练种子×SAMPLING_COUNT次采样</h1><p>RESULT_SCOPE。该分析仅复用已保存输出，0新增模型调用。MDM在四个观测条件下复用同一批仅文本动作，不将四倍上下文当成独立输出。固定32候选重算检索，不计算小样本FID或新的条件MM。</p><p>扰动与干净输出成对共享模型、文本、采样噪声和完整GT。分数越小越好（R@1除外）；Matching是评测器中的文本距离，不能代替动作顺序、保持阶段或质量的人工审阅。误差和地面量为关节代理。人工语义审阅待完成，不是正式test或真实设备结论。</p><section><h2>相同预算阶段汇总</h2><div id="summary"></div></section><section><h2>逐来源：头部控制与文本距离</h2><label>观测条件 <select id="variant"><option value="clean">干净</option><option value="acc_noise">加速度噪声σ0.1m/s²</option><option value="mount_rotation">安装旋转10°</option><option value="middle_gap">中部缺失约20%</option></select></label><p>每个点为一个来源，控制模型先对三个训练种子及SAMPLING_COUNT次采样取均值。悬停查看ID、文本、位置误差、Matching、jerk和穿透；所有来源均展示。向左表示局部误差减小，向下表示文本距离减小，两种证据需结合看。</p><svg id="scatter" viewBox="0 0 900 470" role="img" aria-label="全部来源头部误差与文本匹配"></svg><div id="source-table"></div></section><section><h2>扰动减干净条件的配对退化</h2><p>先对三个训练种子及SAMPLING_COUNT次采样取来源均值，再对32个来源bootstrap。区间以32个独立来源为单位重采样，不将重复输出当成独立来源；阶段结果仍需等待最终3×3交付。</p><div id="effects"></div></section><script>
const names={MDM:'MDM仅文本',absolute:'绝对编码',controlnet:'ControlNet式',clean:'干净',acc_noise:'加速度噪声',mount_rotation:'安装旋转',middle_gap:'中部缺失'},colors={MDM:'#8457a1',absolute:'#087b94',controlnet:'#c47330'};
const cols=[['observed_relative_position_mean_m','头相对误差cm',100],['observed_relative_velocity_RMSE_m_s','头速度误差m/s',1],['matching_score','Matching',1],['R_precision_top1_32candidate','R@1',1],['jerk_absolute_m_s3','全身jerk',1],['floor_penetration_mean_proxy_m','穿透mm',1000],['GT_contact_horizontal_speed_proxy_m_s','GT接触足速m/s',1],['GT_contact_coverage','GT接触覆盖率',1]];
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),num=(v,f=1)=>v==null?'无接触/缺失':(v*f).toFixed(4),table=(h,rows)=>'<table><thead><tr>'+h.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
let data;function draw(){const rows=data.per_source.filter(r=>r.variant===document.getElementById('variant').value),svg=document.getElementById('scatter'),xmax=Math.max(...data.per_source.map(r=>r.metrics.observed_relative_position_mean_m))*110,ymax=Math.max(...data.per_source.map(r=>r.metrics.matching_score))*1.1,x=v=>65+790*v/xmax,y=v=>405-345*v/ymax;
svg.innerHTML='<path d="M65 40V405H860" fill="none" stroke="#64748b"/>'+Array.from({length:6},(_,i)=>'<text x="'+x(xmax*i/5)+'" y="430">'+(xmax*i/5).toFixed(1)+'</text><text x="20" y="'+y(ymax*i/5)+'">'+(ymax*i/5).toFixed(1)+'</text>').join('')+'<text x="340" y="460">头部相对位置误差cm↓</text><text x="20" y="20">Matching↓</text>'+Object.entries(colors).map(([a,c],i)=>'<text fill="'+c+'" x="'+(110+i*220)+'" y="25">'+names[a]+'</text>').join('')+rows.map(r=>'<circle cx="'+x(r.metrics.observed_relative_position_mean_m*100)+'" cy="'+y(r.metrics.matching_score)+'" r="4" fill="'+colors[r.arm]+'" opacity=".75"><title>'+esc(r.motion_id+' '+names[r.arm]+' '+r.caption+' | '+cols.map(([k,n,f])=>n+': '+num(r.metrics[k],f)).join(' | '))+'</title></circle>').join('');
document.getElementById('source-table').innerHTML=table(['来源','文本','方法',...cols.map(c=>c[1])],rows.map(r=>[r.motion_id,r.caption,names[r.arm],...cols.map(([k,n,f])=>num(r.metrics[k],f))]));}
fetch('results.json').then(r=>r.json()).then(d=>{data=d;document.getElementById('summary').innerHTML=table(['方法','条件','输出数','来源数',...cols.map(c=>c[1])],d.summary.map(r=>[names[r.arm],names[r.variant],r.outputs,r.sources,...cols.map(([k,n,f])=>num(r.metrics[k],f))]));document.getElementById('effects').innerHTML=table(['方法/扰动',...cols.map(c=>c[1]+'变化 [95%CI]')],Object.entries(d.paired_degradation).map(([id,m])=>[id,...cols.map(([k,n,f])=>num(m[k].mean_difference,f)+' ['+m[k].source_bootstrap95CI.map(v=>num(v,f)).join(', ')+']')]));document.getElementById('variant').onchange=draw;draw();document.body.dataset.ready='true';});
</script></html>'''.replace('SAMPLING_COUNT','3' if PHASE=='full' else '2').replace('RESULT_SCOPE','全部预定3×3采样的完整数值；最终交付还需浏览器核验' if PHASE=='full' else '预先顺序的前两次采样，全部三个训练种子的平衡阶段结果，最终第三次采样仍进行中'))
    write(OUT/'completion_delivery.json',dict(status='numeric_export_completed_browser_pending',results=artifact(OUT/'results.json'),model_calls=0))
    print(dict(status=data['status'],context_rows=len(selected),sources=32,report=str(OUT/'index.html')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['first','full']);PHASE=p.parse_args().phase
    OUT=ROOT/('outputs/itm_rework/analysis/publication-robustness-results-20261021-v3-'+PHASE)
    main()
