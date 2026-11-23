#!/usr/bin/env python3
"""CPU-only paired source effects and full-body FID explanation, no sampling."""
import csv
import html
import json
from pathlib import Path
import numpy as np
from itm.models.mdm_correction import ROOT, read, verify, artifact
from run_expanded_canonical_training import write

BASE = ROOT/'outputs/itm_rework/analysis/publication-motionlab-formal-20261017-v3'
DELIVERY = ROOT/'outputs/itm_rework/protocol/publication_motionlab_formal_delivery_20261017_v3'
PLAN = ROOT/'docs/itm_rework/protocol/publication_motionlab_formal_20261017_v3/plan.json'
OUT = ROOT/'outputs/itm_rework/analysis/publication-motionlab-results-20261018-v1'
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
    ('floor_penetration_mean_proxy_m', '地面穿透代理 m', 1),
]


def main():
    if OUT.exists(): raise FileExistsError(OUT)
    assert read(BASE/'completion_delivery.json')['status'] == 'passed'
    numeric = read(DELIVERY/'numeric_delivery.json'); assert numeric['status'] == 'passed'
    assert numeric['plan'] == artifact(PLAN) and numeric['final_predictions'] == 1884
    live, plan = read(BASE/'live.json'), read(PLAN)
    with (BASE/'per_source.csv').open(encoding='utf-8-sig') as stream: rows = list(csv.DictReader(stream))
    assert len(rows) == 1884
    ids = [r['motion_id'] for r in plan['examples']]; assert len(ids) == 157
    grouped = {}
    for row in rows: grouped.setdefault((row['arm'], row['motion_id']), []).append(row)
    assert all(len(grouped[(arm, mid)]) == count for arm, count in [('motionlab_text', 3), ('motionlab_imu', 9)] for mid in ids)
    keys = [key for key, _, _ in METRICS if key not in ('FID_fullbody', 'Diversity_150pairs')]
    rng = np.random.RandomState(20261018); paired = []; summary = {}
    for key in keys:
        source_rows = []
        for mid in ids:
            values = {}
            for arm in ('motionlab_text', 'motionlab_imu'):
                numbers = [float(row[key]) for row in grouped[(arm, mid)] if row[key]]
                values[arm] = float(np.mean(numbers)) if numbers else None
            if all(value is not None for value in values.values()):
                source_rows.append(dict(motion_id=mid, text=values['motionlab_text'], imu=values['motionlab_imu'], difference=values['motionlab_imu']-values['motionlab_text']))
        difference = np.array([r['difference'] for r in source_rows])
        bootstrap = difference[rng.randint(len(difference), size=(10000, len(difference)))].mean(-1)
        summary[key] = dict(mean_difference=float(difference.mean()), source_bootstrap95CI=np.quantile(bootstrap, [.025, .975]).tolist(),
                            valid_sources=len(source_rows), imu_lower_sources=int((difference < 0).sum()), imu_higher_sources=int((difference > 0).sum()))
        for arm, field in [('motionlab_text', 'text'), ('motionlab_imu', 'imu')]:
            expected = live['summary'][arm][key]['mean']
            assert np.isclose(np.mean([r[field] for r in source_rows]), expected, atol=1e-12, rtol=1e-12)
        paired.extend(dict(metric=key, **r) for r in source_rows)
    OUT.mkdir(parents=True)
    with (OUT/'paired_sources.csv').open('x', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=['metric', 'motion_id', 'text', 'imu', 'difference']); writer.writeheader(); writer.writerows(paired)
    components = []; gt_diversity = None
    for entry in live['passes']:
        with np.load(DELIVERY/(entry['id']+'-embeddings.npz')) as z:
            gt, generated = z['GT'].astype(float), z['generated'].astype(float)
        mean_term = float(np.square(gt.mean(0)-generated.mean(0)).sum())
        fid = entry['metrics']['FID_fullbody']['mean']; assert fid-mean_term >= -1e-10
        components.append(dict(id=entry['id'], arm=entry['arm'], training_seed=entry['training_seed'], sampling_seed=entry['sampling_seed'],
                               FID=fid, mean_term=mean_term, covariance_term=fid-mean_term))
        div = plan['diversity']; value = float(np.linalg.norm(gt[div['first']]-gt[div['second']], axis=-1).mean())
        if gt_diversity is None: gt_diversity = value
        else: assert abs(value-gt_diversity) < 1e-12
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
    for ax, (key, title, scale) in zip(axes.flat, [
        ('observed_relative_position_mean_m', 'Head relative error (cm)', 100),
        ('head_or_wrists_position_joint_proxy_m', 'World head error (m)', 1),
        ('matching_score', 'Text-motion matching', 1),
        ('observed_relative_jerk_mean_m_s3', 'Head relative jerk (m/s3)', 1)]):
        selected = [r for r in paired if r['metric'] == key]
        x = np.array([r['text'] for r in selected])*scale; y = np.array([r['imu'] for r in selected])*scale
        limit = max(x.max(), y.max())*1.04
        ax.scatter(x, y, s=16, alpha=.7, c=np.where(y < x, '#168154', '#c75038'))
        ax.plot([0, limit], [0, limit], '--', color='#64748b'); ax.set(xlim=(0, limit), ylim=(0, limit), xlabel='MotionLab text only', ylabel='MotionLab + head IMU', title=title)
        ax.set_aspect('equal'); ax.text(.03, .94, f'IMU lower in {(y<x).sum()}/157 sources', transform=ax.transAxes)
    fig.suptitle('All157 sources | average repeats within model, then training seeds | four lower-is-better axes')
    for ext in ('png', 'pdf'): fig.savefig(OUT/('paired_sources.'+ext), dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4.3), constrained_layout=True)
    values = [[np.mean([r[key] for r in components if r['arm'] == arm]) for arm in ('motionlab_text', 'motionlab_imu')] for key in ('mean_term', 'covariance_term')]
    ax.bar(['Text only', 'Text + head IMU'], values[0], color='#7a56a8', label='Mean term')
    ax.bar(['Text only', 'Text + head IMU'], values[1], bottom=values[0], color='#16a085', label='Covariance term')
    ax.set(ylabel='Full-body FID', title='Common evaluator | all157 sources per pass | mean of sampling repeats / seeds'); ax.legend()
    for ext in ('png', 'pdf'): fig.savefig(OUT/('FID_components.'+ext), dpi=180)
    plt.close(fig)
    evidence = dict(status='passed', formal_plan=artifact(PLAN), numerical_delivery=artifact(DELIVERY/'numeric_delivery.json'), browser_delivery=artifact(DELIVERY/'browser/browser_check.json'),
                    population_rows=1884, unique_sources=157, source_bootstraps=10000, bootstrap_seed=20261018, paired_effects=summary,
                    FID_components=components, GT_diversity=gt_diversity, training_updates=0, generator_forwards=0,
                    limits='Average existing seeds/repeats within each source before resampling157 source units. No held-out-subject inference, no per-source FID, no conditional Multimodality claim.')
    write(OUT/'results.json', evidence)
    table = []
    for key, label, scale in METRICS:
        cells = [html.escape(label)]
        for arm in ('motionlab_text', 'motionlab_imu'):
            value = live['summary'][arm][key]; cells.append(f"{value['mean']*scale:.6f}"+(f" ± {value['training_seed_std']*scale:.6f}" if value['training_seed_std'] is not None else ''))
        effect = summary.get(key)
        cells.append((f"{effect['mean_difference']*scale:.6f} [{effect['source_bootstrap95CI'][0]*scale:.6f}, {effect['source_bootstrap95CI'][1]*scale:.6f}] (N={effect['valid_sources']})") if effect else '群体指标不作逐来源区间')
        table.append('<tr>'+''.join('<td>'+value+'</td>' for value in cells)+'</tr>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MotionLab完整结果分析</title>
<style>body{font:16px/1.7 system-ui;max-width:1250px;margin:25px auto;padding:0 18px;color:#163046}table{border-collapse:collapse;width:100%;font-size:14px}th,td{border:1px solid #d8e0e8;padding:8px;text-align:left}img{width:100%}a{color:#076a93}.scroll{overflow:auto}</style>
<a href="/">ITM首页</a> · <a href="/static/motionlab-v3-review.html">全部157来源动作／训练曲线</a> · <a href="results.json">完整数值JSON</a> · <a href="paired_sources.csv">逐来源差值CSV</a>
<h1>MotionLab：头部控制有增益，生成指标有取舍</h1>
<p>1280train／157val、三训练种子和三采样重复；Text-only无训练种子，471条输出；Text＋IMU为1413条。全部1884条、66588项控制／质量标量、12组独立FID及321个浏览器视图核验通过。实际管线8小时15分13秒。</p>
<p>控制改善较明确；R@1略降，Matching与FID的变化不能替代行为、顺序和保持阶段审阅。模型／tokenizer／先验和采样器与MDM不同，跨基座不能归为单因素架构优势。未自动替换已登记主方法。</p>
<div class="scroll"><table><thead><tr><th>指标</th><th>仅文本</th><th>Text＋IMU（均值±训练种子SD）</th><th>IMU减文本：来源差值与95%区间</th></tr></thead><tbody>'''+''.join(table)+'''</tbody></table></div>
<p>先在每个来源内平均采样重复和训练种子，再以157个来源为单位做10000次bootstrap；区间不等于跨受试者泛化。FID／Diversity为完整组指标，不计算单来源FID。</p>
<h2>全部来源的改善与退步</h2><img src="paired_sources.png" alt="全部157来源成对误差和Matching对照"><a href="paired_sources.pdf">下载PDF</a>
<h2>FID度量整个动作分布</h2><img src="FID_components.png" alt="全身FID均值项与协方差项"><p>FID只比较共同评测器中动作特征分布的均值和协方差，不判断哪一帧动作顺序正确，也不衡量头部IMU遵从。该图使用全部157个全身动作，没有裁剪未观测关节。</p>
<p>GT Diversity（相同150对）为'''+f'{gt_diversity:.6f}'+'''。Diversity不以越大越好，也不等于固定文本＋IMU下的条件Multimodality；后者仍待32组×10次的独立实验。</p>
<p>动作审阅仍固定001539／002137／014437／012696并开放全部来源与种子，不按分数重新挑例。头部为关节代理；地面与接触指标有有效分母，真实安装点闭环未认证。当前仍是开发val，没有正式test。</p></html>'''
    (OUT/'index.html').write_text(page)
    print(json.dumps(dict(status='passed', paired_effects=summary, GT_diversity=gt_diversity), ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
