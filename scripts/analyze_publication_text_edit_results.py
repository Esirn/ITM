#!/usr/bin/env python3
"""Explain completed text edits from saved outputs only; no model calls."""
import html
from pathlib import Path
import numpy as np
from itm.models.mdm_correction import ROOT,read,artifact
from run_expanded_canonical_training import write
from publication_multimodality_metrics import bootstrap_means

BASE=ROOT/'outputs/itm_rework/analysis/publication-text-edits-20261020-v1'
OUT=ROOT/'outputs/itm_rework/analysis/publication-text-edit-results-20261020-v1'
ARMS=['MDM','absolute','controlnet','frozen_copy'];LABELS=['MDM','Absolute','ControlNet-style','Frozen-copy']


def main():
    if OUT.exists():raise FileExistsError(OUT)
    assert read(BASE/'completion_delivery.json')['status']=='passed'
    summary=read(BASE/'summary.json');passes=[read(p) for p in sorted((BASE/'passes').glob('*.json'))];rows=[r for p in passes for r in p['rows']]
    assert len(rows)==720
    keys=['observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s','matching_score','three_caption_target_preferred','floor_penetration_mean_proxy_m']
    pooled={};sources=sorted({r['motion_id'] for r in rows})
    for arm in ARMS:
        selected=[r for r in rows if r['arm']==arm];values={}
        for key in keys:
            seed_values=[np.mean([r['metrics'][key] for r in selected if r['training_seed']==s]) for s in sorted({r['training_seed'] for r in selected},key=lambda s:s or 0)]
            source_values=[np.mean([r['metrics'][key] for r in selected if r['motion_id']==mid]) for mid in sources]
            expected=np.mean([summary['summary'][arm][v]['metrics'][key]['mean'] for v in ['clap','wave','tpose']])
            assert np.isclose(np.mean(seed_values),expected,atol=1e-12)
            values[key]=dict(mean=float(np.mean(seed_values)),training_seed_std=float(np.std(seed_values,ddof=1)) if len(seed_values)>1 else None,
                source_bootstrap95CI=bootstrap_means(source_values,seed=20261020),source_values=source_values)
        pooled[arm]=values
    displacement=read(BASE/'edit_displacements.json')['rows'];assert len(displacement)==720
    effects={}
    for arm in ['absolute','controlnet','frozen_copy']:
        effects[arm+'_minus_MDM']={key:dict(mean_difference=float(np.mean(np.array(pooled[arm][key]['source_values'])-pooled['MDM'][key]['source_values'])),
            source_bootstrap95CI=bootstrap_means(np.array(pooled[arm][key]['source_values'])-pooled['MDM'][key]['source_values'],seed=20261020)) for key in keys}
    OUT.mkdir(parents=True)
    write(OUT/'results.json',dict(status='passed',source=artifact(BASE/'completion_delivery.json'),pooled=pooled,paired_effects=effects,
        source_count=8,edited_outputs=720,reused_original=240,model_forwards=0,training_updates=0,semantic_reviews_added=0))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.4));x=np.arange(3);width=.19
    for i,(arm,color) in enumerate(zip(ARMS,['#7c53ad','#086f8c','#aa4d2a','#268447'])):
        for ax,key,scale in [(axes[0],'matching_score',1),(axes[1],'observed_relative_position_mean_m',100)]:
            means=[summary['summary'][arm][v]['metrics'][key]['mean']*scale for v in ['clap','wave','tpose']]
            ax.bar(x+(i-1.5)*width,means,width,color=color,label=LABELS[i])
    for ax in axes:ax.set_xticks(x,['Clap','Wave right hand','T-pose']);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel('Requested-caption Matching (lower)');axes[1].set_ylabel('Head relative joint error (cm; lower)');axes[0].legend(fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'text_edit_tradeoffs.png',dpi=170);fig.savefig(OUT/'text_edit_tradeoffs.pdf');plt.close(fig)
    cells=[]
    for arm,label in zip(ARMS,LABELS):
        for variant in ['clap','wave','tpose']:
            r=summary['summary'][arm][variant]['metrics'];values=[label,variant]
            for key,scale in [('observed_relative_position_mean_m',100),('matching_score',1),('three_caption_target_preferred',100),('floor_penetration_mean_proxy_m',1000)]:
                v=r[key];values.append(f"{v['mean']*scale:.4f}"+(f" ± {v['training_seed_std']*scale:.4f}" if v['training_seed_std'] is not None else ''))
            cells.append('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in values)+'</tr>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>固定IMU文本编辑完整结果</title><style>body{font:16px/1.7 system-ui;max-width:1200px;margin:24px auto;padding:0 18px;color:#163046}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #d8e0e8}img{width:100%}a{color:#076a93}.scroll{overflow:auto}</style>
<a href="/">ITM首页</a> · <a href="/static/text-edit-review.html">全部8来源动作、三文本和腕轨迹</a> · <a href="results.json">完整来源区间JSON</a> · <a href="../publication-text-edits-20261020-v1/per_sample.csv">逐样本CSV</a>
<h1>文本可改变手臂动作，但轻量绝对模型存在语义与种子稳定性限制</h1>
<p>全部720条编辑结果、240条原文本参照已交付，实际1小时23分59秒。660条新采样、60条完全同文本复用，四个原文本历史重放特征／关节差均0；19440项标量、控制／噪声指纹和240个浏览器视图通过。</p>
<p>轻量绝对的三文本目标偏好占比为拍手77.78%、挥手61.11%、侧平举100%；ControlNet式分别100%、100%、97.22%，冻结复制层98.61%、100%、97.22%。这是三个冻结文本的封闭集合距离诊断，不是标准R-precision或人类成功率。动作变化、距离更近都不能单独证明完整语义成功。</p>
<p>这8个来源特意选为低头动、站立。MDM在拍手和挥手下的头部误差还低于轻量绝对，保留该反例。不能把157来源配对控制收益直接推广为每个文本编辑条件都更好，也不按看到的结果修改提示／超参或自动采用候选。</p>
<div class="scroll"><table><thead><tr><th>方法</th><th>文本</th><th>头部相对误差cm</th><th>Matching↓</th><th>三文本目标最近%</th><th>地面穿透代理mm</th></tr></thead><tbody>'''+''.join(cells)+'''</tbody></table></div>
<p>±为三训练种子标准差，MDM仅一个冻结基座。仅先在来源内平均种子和采样，再作2000次来源bootstrap；8个选择过的来源不能代表全部动作。来源区间在JSON中，未作多重比较校正。原始GT手臂不是编辑后的答案，不计算编辑全身MPJPE、根误差、GT接触足速或FID。</p>
<img src="text_edit_tradeoffs.png" alt="全部三文本的匹配与头部控制取舍"><a href="text_edit_tradeoffs.pdf">下载PDF</a>
<p>手腕距离、右腕高度、行为顺序及保持阶段在动作页中可同步审阅；初始审阅状态保留未审，没有用渲染通过代替人工语义认证。关节和地面量仍是代理，真实安装点恢复未认证。</p>
<p>下一独立实验为<a href="/static/sensor-review.html?stage=formal">单头／双腕／头＋双腕同预算训练</a>，之后自动接续完整157来源评价。论文与活动方法保持原状态。</p></html>'''
    (OUT/'index.html').write_text(page)
    print(dict(status='passed',sources=8,edited_outputs=720,pooled={a:{k:v['mean'] for k,v in p.items()} for a,p in pooled.items()}))


if __name__=='__main__':main()
