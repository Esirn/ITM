#!/usr/bin/env python3
"""Complete static diagnostic synthesis from frozen results; no model calls."""
import html
from pathlib import Path
import numpy as np
from itm.models.mdm_correction import ROOT,read,artifact
from run_expanded_canonical_training import write
from publication_multimodality_metrics import bootstrap_means
from publication_static_diagnostic_metrics import VARIANTS

BASE=ROOT/'outputs/itm_rework/analysis/publication-static-diagnostics-20261020-v1'
OUT=ROOT/'outputs/itm_rework/analysis/publication-static-results-20261020-v1'
LABELS={'MDM':'MDM仅文本','absolute':'单头绝对编码','delta':'差分候选','observed':'原始观测','physical_static':'有效静态','zero_acc_orientation':'零加速度＋朝向变化','missing':'缺失'}


def main():
    if OUT.exists():raise FileExistsError(OUT)
    assert read(BASE/'completion_delivery.json')['status']=='passed'
    plan=read(ROOT/'docs/itm_rework/protocol/publication_static_diagnostics_20261020_v1/plan.json')
    sources={r['motion_id']:r['diagnostic_group'] for r in plan['examples']}
    passes=[read(p) for p in sorted((BASE/'passes').glob('*.json'))];rows=[r for p in passes for r in p['rows']];assert len(rows)==1008
    keys=['head_world_speed_RMS_m_s','head_relative_speed_RMS_m_s','matching_score','jerk_absolute_m_s3','floor_penetration_mean_proxy_m']
    tables=[];scalar=0
    for group in ['all12','low_head_standing','orientation_excursion']:
        mids=[mid for mid,g in sources.items() if group=='all12' or g==group]
        for arm in ['MDM','absolute','delta']:
            for v in VARIANTS:
                selected=[r for r in rows if r['arm']==arm and r['variant']==v and r['motion_id'] in mids];metrics={}
                assert len(selected)==len(mids)*(3 if arm=='MDM' else 9)
                for key in keys:
                    seedmeans=[np.mean([r['metrics'][key] for r in selected if r['training_seed']==s]) for s in sorted({r['training_seed'] for r in selected},key=lambda x:x or 0)]
                    values=[np.mean([r['metrics'][key] for r in selected if r['motion_id']==mid]) for mid in mids]
                    mean=float(np.mean(seedmeans));assert np.isclose(mean,np.mean(values),atol=1e-12,rtol=1e-12)
                    if group=='all12':assert np.isclose(mean,read(BASE/'summary.json')['summary'][arm][v]['metrics'][key]['mean'],atol=1e-12,rtol=1e-12)
                    metrics[key]=dict(mean=mean,training_seed_std=float(np.std(seedmeans,ddof=1)) if len(seedmeans)>1 else None,
                        source_bootstrap95CI=bootstrap_means(values,seed=20261020),source_values=dict(zip(mids,map(float,values))))
                    scalar+=1
                tables.append(dict(group=group,arm=arm,variant=v,sources=len(mids),samples=len(selected),metrics=metrics))
    pairs=read(BASE/'responses.json')['rows'];effects={}
    for group in ['all12','low_head_standing','orientation_excursion']:
        for arm in ['absolute','delta']:
            for pair in sorted({r['pair'] for r in pairs}):
                selected=[r for r in pairs if r['arm']==arm and r['pair']==pair and (group=='all12' or sources[r['motion_id']]==group)]
                effects[group+'/'+arm+'/'+pair]={}
                for key in ['head_relative_response_RMS_m','unobserved_relative_response_RMS_m','head_world_response_RMS_m']:
                    values=[np.mean([r[key] for r in selected if r['motion_id']==mid]) for mid,g in sources.items() if group=='all12' or g==group]
                    effects[group+'/'+arm+'/'+pair][key]=dict(mean=float(np.mean(values)),source_bootstrap95CI=bootstrap_means(values,seed=20261020))
    OUT.mkdir(parents=True)
    write(OUT/'results.json',dict(status='passed',tables=tables,response_effects=effects,aggregate_scalar_checks=scalar,source=artifact(BASE/'completion_delivery.json'),
        elapsed_seconds=read(ROOT/'outputs/itm_rework/method/publication_static_diagnostics_authorized_20261020_v1/queue_status.json')['elapsed_seconds'],
        model_calls=0,semantic_reviews_added=0,formal_test=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4.4));x=np.arange(4);w=.24
    for i,(arm,color) in enumerate(zip(['MDM','absolute','delta'],['#7c53ad','#086f8c','#aa4d2a'])):
        selected=[r for r in tables if r['group']=='low_head_standing' and r['arm']==arm]
        for ax,key,scale in zip(axes,keys[::2],[1,1,1000]):
            # keys[::2] selects world speed, Matching and penetration.
            values=[next(r for r in selected if r['variant']==v)['metrics'][key] for v in VARIANTS]
            ax.bar(x+(i-1)*w,[r['mean']*scale for r in values],w,yerr=[(r['training_seed_std'] or 0)*scale for r in values],capsize=2,color=color,label={'MDM':'MDM','absolute':'Absolute','delta':'Delta'}[arm])
    for ax,label in zip(axes,['Head world speed RMS (m/s; descriptor)','Matching (lower)','Floor penetration proxy (mm; lower)']):
        ax.set_xticks(x,['Observed','Valid static','Zero a + turn','Missing'],rotation=20);ax.set_ylabel(label);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].legend(fontsize=8);fig.suptitle('All8 predeclared low-head sources; 3 training seeds x 3 draws (MDM: 3 draws)')
    fig.tight_layout();fig.savefig(OUT/'static_tradeoffs.png',dpi=170);fig.savefig(OUT/'static_tradeoffs.pdf');plt.close(fig)
    cells=[]
    for r in tables:
        values=[r['group'],LABELS[r['arm']],LABELS[r['variant']],str(r['sources'])]
        for k in keys:
            m=r['metrics'][k];scale=1000 if k=='floor_penetration_mean_proxy_m' else 1
            values.append(f"{m['mean']*scale:.5f}"+(f" ± {m['training_seed_std']*scale:.5f}" if m['training_seed_std'] is not None else ''))
        cells.append('<tr>'+''.join('<td>'+html.escape(x)+'</td>' for x in values)+'</tr>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>静态／缺失诊断完整结果</title><style>body{font:16px/1.7 system-ui;max-width:1250px;margin:24px auto;padding:0 18px;color:#163046}table{border-collapse:collapse;width:100%}td,th{padding:7px;border:1px solid #d8e0e8}.scroll{overflow:auto}img{width:100%}</style><a href="/static/static-diagnostic-review.html">全部12来源四条件动作、输入及匀速参照</a> · <a href="results.json">完整来源区间JSON</a> · <a href="../publication-static-diagnostics-20261020-v1/per_sample.csv">逐样本CSV</a><h1>有效静态与缺失不同，但非零控制不能保证更好的生成</h1><p>完整452次生成（432干预＋20历史重放），约46分36秒；12来源、绝对／差分各三训练种子和三次采样。1008条上下文记录、11520项标量、36组噪声及432浏览器组合通过。差分108条有效静态输出与同噪声MDM特征差全部为0；绝对的静态对缺失平均头相对动作响应14.974cm（来源区间10.637～20.203cm），这是动作差异，不是精度。</p><p>全部8个低头动站立来源中，绝对有效静态的头世界速度0.0751m/s，缺失为0.1418m/s；同时Matching为4.1919对3.2122，地面穿透代理11.987mm对0.248mm。原始观测也有相近代价，因此不能把全部问题归因于静态信号。差分静态回到MDM，并没有证明更准确地遵守静态观测。保留该反例，不自动改主方法或挑种子。</p><p>另4个来源按输入朝向变化最大选取，固定朝向干预可能与原文本／身体动作不相容。原GT不是干预后的唯一全身答案，不报告其MPJPE、FID或标准R-precision。零加速度允许匀速平移，速度更低不是普遍更好；相同IMU的两个匀速参考在动作页可查看。神经残差没有物理单位，非零不等于物理闭环。</p><img src="static_tradeoffs.png" alt="8个低头动来源全部三种子结果的控制响应与生成质量取舍"><a href="static_tradeoffs.pdf">PDF</a><p>±为训练种子SD，MDM只有一个冻结基座。来源bootstrap先在来源内平均种子／采样，完整区间在JSON；12个有意选定来源不代表总体，未作多重比较校正。人工动作语义审阅待完成，真实安装点恢复及真实设备尚未认证，单头绝对主线／差分候选身份保持用户决定。</p><div class="scroll"><table><thead><tr><th>组</th><th>方法</th><th>条件</th><th>来源</th><th>头世界速度m/s</th><th>头相对速度m/s</th><th>Matching↓</th><th>全身jerk</th><th>穿透代理mm</th></tr></thead><tbody>'''+''.join(cells)+'''</tbody></table></div></html>'''
    (OUT/'index.html').write_text(page)
    print(dict(status='passed',tables=36,aggregate_scalar_checks=scalar,model_calls=0),flush=True)


if __name__=='__main__':main()
