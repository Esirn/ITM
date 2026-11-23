#!/usr/bin/env python3
"""Explain the completed temporal ablation using only verified existing results."""
import csv
import html
import json
from pathlib import Path
import numpy as np
from itm.models.mdm_correction import ROOT, read, artifact
from run_expanded_canonical_training import write

BASE = ROOT/'outputs/itm_rework/analysis/publication-temporal-full-20261018-v2'
DELIVERY = ROOT/'outputs/itm_rework/protocol/publication_temporal_full_delivery_20261018_v2'
OUT = ROOT/'outputs/itm_rework/analysis/publication-temporal-results-20261019-v1'
METRICS = [
    ('observed_relative_position_mean_m', '头部相对位置 cm↓', 100),
    ('head_or_wrists_position_joint_proxy_m', '世界头部位置 m↓', 1),
    ('observed_relative_velocity_RMSE_m_s', '头部相对速度 m/s↓', 1),
    ('root_relative_MPJPE_m', '全身相对MPJPE cm↓', 100),
    ('root_path_RMSE_m', '根轨迹RMSE m↓', 1),
    ('matching_score', 'Matching↓', 1),
    ('R_precision_top1_32candidate', 'R@1 %↑', 100),
    ('FID_fullbody', '全身FID↓', 1),
    ('Diversity_150pairs', 'Diversity', 1),
    ('observed_relative_jerk_mean_m_s3', '头部相对jerk m/s³', 1),
    ('GT_contact_horizontal_speed_proxy_m_s', 'GT接触足速代理 m/s', 1),
    ('floor_penetration_mean_proxy_m', '地面穿透代理 mm', 1000),
]


def main():
    if OUT.exists(): raise FileExistsError(OUT)
    assert read(BASE/'completion_delivery.json')['status'] == 'passed'
    numerical = read(DELIVERY/'numeric_delivery.json'); assert numerical['status'] == 'passed' and numerical['public_prediction_replays'] == 3297
    summary = read(BASE/'summary.json')['summary']; paired = read(BASE/'paired_analysis.json')
    audit = read(BASE/'audit.json'); assert audit['control_quality_scalar_replays'] == 102207
    with (BASE/'per_source.csv').open(encoding='utf-8-sig') as stream: rows = list(csv.DictReader(stream))
    assert len(rows) == 3297
    grouped = {}
    for row in rows: grouped.setdefault((row['arm'], row['motion_id']), []).append(row)
    ids = sorted({row['motion_id'] for row in rows}); assert len(ids) == 157
    assert all(len(grouped[(arm, mid)]) == count for arm, count in [('MDM', 3), ('absolute', 9), ('framewise', 9)] for mid in ids)
    for key, _, _ in METRICS:
        if key in ('FID_fullbody', 'Diversity_150pairs'): continue
        for arm in ('absolute', 'framewise'):
            means = [np.mean([float(r[key]) for r in grouped[(arm, mid)] if r[key]]) for mid in ids]
            assert np.isclose(np.mean(means), summary[arm][key]['mean'], atol=1e-12, rtol=1e-12)
    OUT.mkdir(parents=True)
    result = dict(status='passed', summary=summary, paired_groups=paired['groups'], numerical_delivery=artifact(DELIVERY/'numeric_delivery.json'),
                  summary_source=artifact(BASE/'summary.json'), paired_source=artifact(BASE/'paired_analysis.json'),
                  population_rows=3297, new_predictions=1413, reused_predictions=1884, unique_sources=157,
                  source_bootstraps=2000, primary_temporal_advantage_supported=False, equivalence_claim=False,
                  training_updates=0, generator_forwards=0, semantic_reviews_added=0)
    write(OUT/'results.json', result)
    body = []
    for key, label, scale in METRICS:
        cells = [html.escape(label)]
        for arm in ('absolute', 'framewise'):
            value = summary[arm][key]
            cells.append(f"{value['mean']*scale:.6f}"+(f" ± {value['training_seed_std']*scale:.6f}" if value['training_seed_std'] is not None else ''))
        effect = paired['groups']['all']['metrics'].get(key)
        if effect:
            lo, hi = effect['source_bootstrap95CI']
            cells.append(f"{effect['mean_framewise_minus_absolute']*scale:.6f} [{lo*scale:.6f}, {hi*scale:.6f}]")
        else: cells.append('完整组指标，不作逐来源区间')
        body.append('<tr>'+''.join('<td>'+cell+'</td>' for cell in cells)+'</tr>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>IMU时序消融完整分析</title>
<style>body{font:16px/1.7 system-ui;max-width:1250px;margin:25px auto;padding:0 18px;color:#163046}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #d8e0e8;padding:8px;text-align:left}img{width:100%}a{color:#076a93}.scroll{overflow:auto}</style>
<a href="/">ITM首页</a> · <a href="/static/temporal-v2-full-review.html">全部157来源四方动作对比</a> · <a href="/static/temporal-v2-review.html">训练曲线／过程预览</a> · <a href="results.json">完整数值JSON</a> · <a href="../publication-temporal-full-20261018-v2/per_source.csv">全部逐来源CSV</a>
<h1>时序编码的主要误差优势尚未得到支持</h1>
<p>时序／逐帧头部相对误差13.493／13.520cm，差值仅0.027cm，来源区间跨零。速度、相对MPJPE、Matching和R@1也没有明确来源区间优势。逐帧的FID略好，世界头部误差较低，但地面穿透代理明显增加。全部取舍保留。</p>
<p>这不是等效性证明，也不说明模型无需时序信息。本消融只去掉IMU编码器的跨帧注意力；冻结MDM本身仍对全序列建模。时间戳、绝对编码、逐层注入和缺失门控不变。两者声明可训练参数均8,705,024，但逐帧单key注意力中的Q/K退化，不宣称有效容量或计算相同。</p>
<p>实际管线4小时7分15秒。三训练种子×8000更新；最终1413条新输出、1884条已核验对照复用，共3297条。102207项控制／质量重放、21组独立FID、471个噪声组及189个浏览器视图通过。数据1280train／157val，没有正式test。</p>
<div class="scroll"><table><thead><tr><th>指标</th><th>时序编码</th><th>逐帧编码</th><th>逐帧减时序：来源均值 [95%区间]</th></tr></thead><tbody>'''+''.join(body)+'''</tbody></table></div>
<p>±为三训练种子标准差。先在每来源内平均3采样和3种子，再做2000次来源bootstrap；不代表跨受试者或设备泛化。FID和Diversity按完整157来源组计算，不计算单来源FID。指标未经多重比较校正，不把探索性诊断重新指定为主要成功标准。</p>
<h2>全部来源的差异</h2><img src="../publication-temporal-full-20261018-v2/paired_sources.png" alt="全部157来源时序与逐帧成对指标"><a href="../publication-temporal-full-20261018-v2/paired_sources.pdf">下载PDF</a>
<p>动态部分误差是预先保留的诊断：逐帧减时序约+0.3265cm，来源区间[+0.0934,+0.5615]cm；不能替代主要头部位置／速度结论。逐帧平均地面穿透代理增加3.054mm，区间[2.340,3.803]mm。所有这些是关节／地面代理，未认证真实传感器安装点或真实接触。</p>
<p>低加速度／低朝向变化两个40来源子组及阈值继续保留在<a href="../publication-temporal-full-20261018-v2/paired_analysis.json">完整来源分析</a>；两组可重叠，低加速度不等于静止。四个预注册案例和全部来源都可回放，不重新挑最有利案例。浏览器通过不代表动作语义已人工认证。</p>
<p>没有自动改动活动方法、删掉时序编码或更换主模型。下一独立实验为<a href="/static/injection-v2-review.html">逐层／仅末层注入</a>：完整时序编码保留，单处固定第8层之后，不扫描位置。</p></html>'''
    (OUT/'index.html').write_text(page)
    print(json.dumps(dict(status='passed', population_rows=3297, unique_sources=157, primary_temporal_advantage_supported=False, model_calls=0)))


if __name__ == '__main__': main()
