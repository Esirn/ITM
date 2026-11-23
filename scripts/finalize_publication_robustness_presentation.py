#!/usr/bin/env python3
"""Append-only final presentation, preserving all frozen experiment artifacts."""
from pathlib import Path
import numpy as np
from itm.models.mdm_correction import ROOT,read,artifact,verify
from run_expanded_canonical_training import write
from publication_multimodality_metrics import bootstrap_means

SOURCE=ROOT/'outputs/itm_rework/analysis/publication-robustness-results-20261021-v5-full'
AUDIT=ROOT/'outputs/itm_rework/analysis/publication-robustness-recovery-20261021-v5'
OUT=ROOT/'outputs/itm_rework/analysis/publication-robustness-completed-20261021-v1'


def main():
    if OUT.exists():raise FileExistsError(OUT)
    delivery=read(AUDIT/'completion_delivery.json');assert delivery['status']=='passed'
    for key in ['numeric','browser','results_browser']:verify(delivery[key])
    data=read(SOURCE/'results.json');official=read(AUDIT/'paired_degradation.json')
    # Use the experiment's frozen bootstrap seed for every displayed column.
    for name,columns in data['paired_degradation'].items():
        arm,variant=name.split('/');clean={r['motion_id']:r for r in data['per_source'] if r['arm']==arm and r['variant']=='clean'}
        pert=[r for r in data['per_source'] if r['arm']==arm and r['variant']==variant]
        for key,entry in columns.items():
            delta=[r['metrics'][key]-clean[r['motion_id']]['metrics'][key] for r in pert if r['metrics'][key] is not None and clean[r['motion_id']]['metrics'][key] is not None]
            entry['source_bootstrap95CI']=bootstrap_means(delta,seed=20261020)
            if key in official['effects'][name]:
                target=official['effects'][name][key]
                np.testing.assert_allclose([entry['mean_difference']]+entry['source_bootstrap95CI'],[target['mean_difference']]+target['source_bootstrap95CI'],atol=1e-12,rtol=0)
                columns[key]=target
    data.update(status='passed',scope='All3 training seeds,3 sampling repeats,32 frozen val sources. Final delivery passed. Synthetic stress; not formaltest or real-device certification.',
        source_bootstrap_seed=20261020,completion_delivery=artifact(AUDIT/'completion_delivery.json'),frozen_source_results=artifact(SOURCE/'results.json'))
    OUT.mkdir();write(OUT/'results.json',data)
    html=(SOURCE/'index.html').read_text()
    html=html.replace('全部预定3×3采样的完整数值；最终交付还需浏览器核验','全部预定3×3已完成：1728条扰动输出＋两次历史重放、83,328项标量重算和928个动作浏览器视图通过')
    html=html.replace('区间以32个独立来源为单位重采样，不将重复输出当成独立来源；阶段结果仍需等待最终3×3交付。','区间以32个独立来源为单位重采样，统一使用原冻结bootstrap种子20261020；不将重复输出当成独立来源。')
    html=html.replace('相同预算阶段汇总','完整3×3共同汇总').replace('全部阶段指标与逐来源退化JSON','完整指标与逐来源退化JSON')
    html=html.replace('<h1>','<p><a href="/static/test-main-review.html">下一步：512来源冻结模型对照（标注待审）</a></p><h1>',1)
    (OUT/'index.html').write_text(html)
    write(OUT/'presentation_checks.json',dict(status='passed',source=artifact(SOURCE/'results.json'),
        experiment_delivery=artifact(AUDIT/'completion_delivery.json'),bootstrap_seed=20261020,official_common_effects_unchanged=True,
        exporter=artifact(Path(__file__)),new_model_calls=0,formal_test=False))
    print(dict(status='prepared_final_presentation',sources=32,context_rows=2688,new_model_calls=0),flush=True)


if __name__=='__main__':main()
