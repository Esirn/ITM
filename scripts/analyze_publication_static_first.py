#!/usr/bin/env python3
"""Describe the predeclared first sampling group, without rerunning any model."""
import html
from pathlib import Path
import numpy as np
from itm.models.mdm_correction import ROOT,read,artifact,verify
from run_expanded_canonical_training import write
from publication_static_diagnostic_metrics import displacement,VARIANTS

BASE=ROOT/'outputs/itm_rework/analysis/publication-static-diagnostics-20261020-v1'
OUT=ROOT/'outputs/itm_rework/analysis/publication-static-first-results-20261020-v1'


def main():
    if OUT.exists():raise FileExistsError(OUT)
    assert read(BASE/'first_delivery.json')['status']=='passed'
    plan=read(ROOT/'docs/itm_rework/protocol/publication_static_diagnostics_20261020_v1/plan.json')
    groups={r['motion_id']:r['diagnostic_group'] for r in plan['examples']}
    pages={};rows=[];responses=[]
    for arm in ['MDM','absolute']:
        jid=f'{arm}-{0 if arm=="MDM" else 20261012}-20261112'
        for v in VARIANTS:
            for mid in groups:
                path=BASE/'cases'/jid/v/(mid+'.json');p=read(path);verify(p['source'])
                pages[arm,v,mid]=p;rows.append(dict(arm=arm,variant=v,motion_id=mid,group=groups[mid],metrics=p['metrics']))
    for mid in groups:
        for a,b in [('physical_static','missing'),('zero_acc_orientation','physical_static'),('observed','physical_static')]:
            responses.append(dict(motion_id=mid,group=groups[mid],pair=a+'--'+b,
                **displacement(pages['absolute',a,mid]['motion'],pages['absolute',b,mid]['motion'])))
    keys=['head_world_speed_RMS_m_s','head_relative_speed_RMS_m_s','matching_score','jerk_absolute_m_s3','floor_penetration_mean_proxy_m']
    table=[]
    for group in ['all12','low_head_standing','orientation_excursion']:
        for arm in ['MDM','absolute']:
            for v in VARIANTS:
                selected=[r for r in rows if r['arm']==arm and r['variant']==v and (group=='all12' or r['group']==group)]
                table.append(dict(group=group,arm=arm,variant=v,sources=len(selected),metrics={k:float(np.mean([r['metrics'][k] for r in selected])) for k in keys}))
    response={}
    for group in ['all12','low_head_standing','orientation_excursion']:
        for pair in sorted({r['pair'] for r in responses}):
            selected=[r for r in responses if r['pair']==pair and (group=='all12' or r['group']==group)]
            response[group+'/'+pair]={k:float(np.mean([r[k] for r in selected])) for k in ['head_relative_response_RMS_m','unobserved_relative_response_RMS_m','head_world_response_RMS_m']}
    OUT.mkdir(parents=True)
    write(OUT/'results.json',dict(status='passed',first_delivery=artifact(BASE/'first_delivery.json'),tables=table,response_summary=response,source_responses=responses,
        trained_seeds=[20261012],sampling_seeds=[20261112],new_qualitative_semantic_approvals=0,model_calls=0,
        limitations='One predeclared training seed / one sample only. No population or final model comparison; speed/spread/response are descriptors, not accuracy. Counterfactual signals have no unique full-body GT.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5));mids=list(groups);x=np.arange(12)
    for ax,key in zip(axes,['head_world_response_RMS_m','unobserved_relative_response_RMS_m']):
        values=[next(r[key] for r in responses if r['motion_id']==mid and r['pair']=='physical_static--missing') for mid in mids]
        ax.bar(x,np.array(values)*100,color=['#086f8c' if groups[mid]=='low_head_standing' else '#aa4d2a' for mid in mids])
        ax.set_xticks(x,mids,rotation=75);ax.set_ylabel(('Head world' if key.startswith('head_world') else 'Unobserved root-relative')+' response RMS (cm)')
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Valid static vs missing, same noise: response is not an accuracy metric (first seed/draw)')
    fig.tight_layout();fig.savefig(OUT/'static_vs_missing.png',dpi=170);fig.savefig(OUT/'static_vs_missing.pdf');plt.close(fig)
    cells=[]
    for r in table:
        values=[r['group'],r['arm'],r['variant'],str(r['sources'])]+[f"{r['metrics'][k]:.5f}" for k in keys]
        cells.append('<tr>'+''.join('<td>'+html.escape(x)+'</td>' for x in values)+'</tr>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>静态诊断首组描述</title><style>body{font:16px/1.7 system-ui;max-width:1250px;margin:24px auto;padding:0 18px;color:#163046}table{border-collapse:collapse;width:100%}td,th{padding:7px;border:1px solid #d8e0e8}.scroll{overflow:auto}img{width:100%}</style><a href="/static/static-diagnostic-review.html">全部12来源与四条件动作</a> · <a href="results.json">完整来源数值</a><h1>首个固定种子／采样：有效静态与缺失产生不同动作响应</h1><p>首组24条干预生成已完成，另含原观测／缺失历史重放。下面仅为第一训练种子20261012、第一采样20261112的过程诊断，其他种子和差分仍在运行，不判断最终优劣。12来源按输入预先选定，蓝色为8个低头动站立来源，棕色为4个朝向变化来源；该组成不代表总体频率。</p><p>有效零加速度＋固定朝向仍有非零神经残差，缺失完全关闭；图中为同噪声下两种输入导致的动作差异。差异越大不代表越准确，头部世界速度越小也不自动更正确，因为零线性加速度本身允许匀速平移。合成干预不存在唯一全身真值，不报告MPJPE、FID或标准R-precision。</p><img src="static_vs_missing.png" alt="全部12来源有效静态对缺失的动作响应"><a href="static_vs_missing.pdf">PDF</a><p>原始／静态／朝向变化／缺失全部动作可在动作页切换。表格把8个低头动来源和4个朝向变化来源分开，保留Matching、全身jerk和地面代理。MDM不读取这些IMU条件，其四列条件复用相同生成；没有四次独立实验。人工动作语义审阅待完成，当前只认证数值和可视化链路。</p><div class="scroll"><table><thead><tr><th>组</th><th>方法</th><th>条件</th><th>来源</th><th>头世界速度m/s</th><th>头相对速度m/s</th><th>Matching↓</th><th>全身jerk</th><th>穿透代理m</th></tr></thead><tbody>'''+''.join(cells)+'''</tbody></table></div></html>'''
    (OUT/'index.html').write_text(page)
    print(dict(status='passed',tables=24,source_responses=36,response_all12={k:v for k,v in response.items() if k.startswith('all12/')},model_calls=0),flush=True)


if __name__=='__main__':main()
