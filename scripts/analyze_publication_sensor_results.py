#!/usr/bin/env python3
"""Append-only correction of omitted summary rows; no inference or old-file edits."""
import html
from pathlib import Path
import numpy as np
from itm.models.mdm_correction import ROOT, read, artifact, verify
from run_expanded_canonical_training import write
from publication_sensor_result_summary import aggregate, ARMS

BASE=ROOT/'outputs/itm_rework/analysis/publication-sensors-full-20261020-v1'
OUT=ROOT/'outputs/itm_rework/analysis/publication-sensor-results-20261020-v1'
LABELS={'MDM':'MDM仅文本','head':'单头','wrists':'双腕','head_wrists':'头＋双腕'}


def main():
    if OUT.exists(): raise FileExistsError(OUT)
    assert read(BASE/'completion_delivery.json')['status']=='passed'
    artifacts=[artifact(p) for p in sorted(BASE.rglob('*.json'))]
    passes=[read(p) for p in sorted((BASE/'passes').glob('*.json'))]
    assert len(passes)==30 and sum(len(p['rows']) for p in passes)==4710
    summary=aggregate(passes)
    scalar=0
    for p in passes:
        for key,value in p['metrics'].items():
            if key in ['FID_fullbody','Diversity_150pairs']:continue
            values=[r['metrics'][key] for r in p['rows'] if r['metrics'].get(key) is not None]
            expected=float(np.mean(values)) if values else None
            assert (expected is None and value['mean'] is None) or np.isclose(expected,value['mean'],atol=1e-12,rtol=1e-12)
            scalar+=1
    for arm in ARMS:
        rows=[r for p in passes if p['arm']==arm for r in p['rows']]
        for key,value in summary[arm].items():
            if key in ['FID_fullbody','Diversity_150pairs']:continue
            means=[np.mean([r['metrics'][key] for r in rows if r['motion_id']==mid and r['metrics'].get(key) is not None])
                for mid in sorted({r['motion_id'] for r in rows}) if any(r['motion_id']==mid and r['metrics'].get(key) is not None for r in rows)]
            assert not means and value['mean'] is None or np.isclose(np.mean(means),value['mean'],atol=1e-12,rtol=1e-12)
            scalar+=1
    # The old summary/receipt remain frozen: they audited raw metrics and rendering,
    # but never asserted that all declared configurations appeared in the table.
    assert set(read(BASE/'summary.json')['summary'])=={'MDM'}
    assert summary['MDM']==read(BASE/'summary.json')['summary']['MDM']
    OUT.mkdir(parents=True)
    result=dict(status='passed',summary=summary,paired_effects=read(BASE/'paired_sources.json')['effects'],
        original_delivery=artifact(BASE/'completion_delivery.json'),original_summary=artifact(BASE/'summary.json'),
        passes=[artifact(p) for p in sorted((BASE/'passes').glob('*.json'))],source_count=157,comparison_samples=4710,
        aggregate_scalar_checks=scalar,training_updates=0,model_forwards=0,semantic_reviews_added=0,
        correction='Original helper hard-coded MDM/absolute/last_layer labels and omitted head/wrists/head_wrists. Raw 4710 motions and per-pass metrics are unchanged. New summary includes all four declared methods.')
    write(OUT/'results.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.2))
    for ax,key,scale,label in zip(axes,['head_observed_relative_position_mean_m','wrists_observed_relative_position_mean_m','matching_score'],[100,100,1],['Head relative joint error (cm)','Wrists relative joint error (cm)','Matching (lower)']):
        means=[summary[a][key]['mean']*scale for a in ARMS]
        std=[(summary[a][key]['training_seed_std'] or 0)*scale for a in ARMS]
        ax.bar(range(4),means,yerr=std,capsize=3,color=['#7c53ad','#086f8c','#aa4d2a','#268447'])
        ax.set_xticks(range(4),['MDM','Head','Wrists','Head+Wrists'],rotation=15);ax.set_ylabel(label);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(OUT/'sensor_tradeoffs.png',dpi=170);fig.savefig(OUT/'sensor_tradeoffs.pdf');plt.close(fig)
    columns=[('head_observed_relative_position_mean_m',100,'头部相对误差cm↓'),('wrists_observed_relative_position_mean_m',100,'双腕相对误差cm↓'),('head_observed_relative_velocity_RMSE_m_s',1,'头速度m/s↓'),('wrists_observed_relative_velocity_RMSE_m_s',1,'双腕速度m/s↓'),('matching_score',1,'Matching↓'),('R_precision_top1_32candidate',1,'R@1↑'),('FID_fullbody',1,'FID↓'),('floor_penetration_mean_proxy_m',1000,'穿透代理mm↓')]
    cells=[]
    for arm in ARMS:
        row=[LABELS[arm]]
        for key,scale,_ in columns:
            value=summary[arm][key];row.append(f"{value['mean']*scale:.5f}"+(f" ± {value['training_seed_std']*scale:.5f}" if value['training_seed_std'] is not None else ''))
        cells.append('<tr>'+''.join('<td>'+html.escape(x)+'</td>' for x in row)+'</tr>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>传感器配置完整结果</title><style>body{font:16px/1.7 system-ui;max-width:1250px;margin:24px auto;padding:0 18px;color:#163046}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #d8e0e8}.scroll{overflow:auto}img{width:100%}a{color:#076a93}</style><a href="/">首页</a> · <a href="/static/sensor-results-review.html?stage=full">全部157来源动作、头／左右腕轨迹</a> · <a href="results.json">完整数值及来源区间</a> · <a href="../publication-sensors-full-20261020-v1/per_sample.csv">4710条逐样本CSV</a><h1>增加双腕观测改善腕部控制，单头仍保留为主场景</h1><p>单头／双腕／头＋双腕同1280train、8000更新、三训练种子；157个开发val来源，三次采样，合计4710条输出。MDM无IMU、无新训练，仅三次采样。全部新增训练与采样约8小时5分10秒，未据结果挑checkpoint或切换活动方法。</p><p>这是新增的汇总更正：旧汇总器写死了其他消融的标签，因此漏列三种传感器配置。原始动作、逐样本数值、独立FID及来源配对分析完整保留；本页只重算汇总，0模型调用、0新增训练。旧浏览器检查只验证动作与有限数值，没有验证汇总行数，已在新检查中补上四行要求。</p><div class="scroll"><table id="results"><thead><tr>'''+''.join('<th>'+html.escape(x)+'</th>' for x in ['方法']+[x[2] for x in columns])+'''</tr></thead><tbody>'''+''.join(cells)+'''</tbody></table></div><img src="sensor_tradeoffs.png" alt="同预算传感器配置控制与语义取舍"><a href="sensor_tradeoffs.pdf">PDF</a><p>误差为头部15／手腕20、21相对骨盆的关节代理，所有方法使用同一组关节；并非真实IMU安装点闭环。±为训练种子SD，MDM的采样波动在JSON另报。头＋双腕相对单头：头误差减少2.587cm（来源95%区间1.911～3.330cm），双腕减少16.534cm（15.017～18.062cm）。双腕相对单头的头误差差异区间跨0，不声称头部控制更好。</p><p>来源配对区间先平均各来源的训练与采样重复，再作2000次来源bootstrap；多个输出不当成独立来源。语义与FID分列，控制改善不代表全面生成优势。数据仍是开发val，人工语义审阅待完成，真实设备和正式test另列；未新增条件Multimodality，未修改论文。</p></html>'''
    (OUT/'index.html').write_text(page)
    for a in artifacts:verify(a)
    write(OUT/'audit.json',dict(status='passed',original_json_files_unchanged=len(artifacts),summary_arms=list(summary),aggregate_scalar_checks=scalar,model_calls=0,script=artifact(Path(__file__))))
    print({a:{k:summary[a][k]['mean'] for k,_,_ in columns} for a in ARMS},flush=True)


if __name__=='__main__':main()
