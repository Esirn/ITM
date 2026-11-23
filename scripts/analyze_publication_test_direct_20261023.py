#!/usr/bin/env python3
"""Five methods on the same512 sources, with deterministic and sampled denominators explicit."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from itm.models.mdm_correction import ROOT, artifact, read, verify
from run_expanded_canonical_training import write
from publication_multimodality_metrics import bootstrap_means
from analyze_publication_test_final_20261023 import final_html, KEYS, summarize_populations

OUT=ROOT/'outputs/itm_rework/analysis/publication-test-direct-20261023-v1'
FINAL=ROOT/'outputs/itm_rework/analysis/publication-test-main-final-results-20261023-v1'
DELIVERY=ROOT/'outputs/itm_rework/protocol/publication_test_direct_20261023_v1'
DIRECT=['simple_text_imu','simple_imu_only']
SEEDS=[20261012,20261013,20261014]


def html():
    s=final_html()
    pairs=[
        ('完整512来源 · 三训练种子与三次采样','同512来源 · 生成与直接回归共同表'),
        ('完整512来源 · 三训练种子 × 三次采样','同512来源 · 五方法共同表'),
        ('四个阶段全部完成，10752条生成输出、333312项动作质量重算及4608个四方动作视图通过。相同512个独立来源、三控制训练种子、三次采样，GT另列512条参考。',
         '冻结生成对照10752条，新增直接Text＋IMU／IMU-only共3072条确定性预测，GT另列512条。确定性方法每来源／训练种子只预测一次，不复制成三次采样。'),
        ('完整512来源动作','五方法完整动作'),
        ('/static/test-main-review.html','/static/test-direct-review.html'),
        ('/analysis-assets/publication-test-main-stage3-results-20261022-v1/index.html','/analysis-assets/publication-test-main-final-results-20261023-v1/index.html'),
        ('已归档的三次采样结果','三生成方法完整3×3结果'),
        ('控制模型先在每个训练种子内平均三次采样，再报告三个训练种子的均值±SD。',
         '生成控制模型先在每训练种子内平均三次采样；直接模型每训练种子只预测一次。随后报告三个训练种子的均值±SD。'),
        ('二十一个','二十七个'),
        ('GT＋MDM＋绝对＋ControlNet式，共2048点','GT＋MDM＋绝对＋ControlNet式＋两个直接基线，共3072点'),
        ('11264','14336'),('2048','3072'),
        ("controlnet:'ControlNet式'", "controlnet:'ControlNet式',simple_text_imu:'直接文本＋IMU',simple_imu_only:'直接仅IMU'"),
        ("controlnet:'#22a8bd'", "controlnet:'#22a8bd',simple_text_imu:'#b45309',simple_imu_only:'#15803d'"),
        ("r.arm==='GT'||r.sampling_seed===Number($('sample').value)&&(r.arm==='MDM'||r.training_seed===Number($('seed').value))",
         "r.arm==='GT'||(['simple_text_imu','simple_imu_only'].includes(r.arm)?r.sampling_seed===0&&r.training_seed===Number($('seed').value):r.sampling_seed===Number($('sample').value)&&(r.arm==='MDM'||r.training_seed===Number($('seed').value)))"),
    ]
    for old,new in pairs:
        assert old in s,old
        s=s.replace(old,new)
    s=s.replace('MDM三次采样取均值，不复制成三个训练种子。',
                'MDM三次采样取均值，不复制成三个训练种子。直接模型仅有三训练种子，不存在独立采样重复。')
    s=s.replace('控制模型先在每训练种子内平均三次采样的群体指标，再报告三个训练种子的均值±SD。',
                '生成控制模型先在每训练种子内平均三次采样的群体指标，直接模型每训练种子一个群体；再报告三个训练种子的均值±SD。')
    s=s.replace('坐标范围始终用全部14336行固定。',
                '坐标范围始终用全部14336行固定。更改生成采样种子不会改变直接模型输出。')
    return s


def main():
    assert not (OUT/'results.json').exists()
    receipt=read(DELIVERY/'numeric_delivery.json');assert receipt['status']=='passed'
    old=read(verify(read(verify(read(FINAL/'completion_delivery.json')['numeric']))['results']))
    assert old['outputs']==10752
    examples={r['motion_id']:r['caption'] for r in old['rows']}
    rows=list(old['rows']);populations=list(old['populations']);by_source=defaultdict(lambda:defaultdict(list))
    evidence=[]
    for ref in receipt['passes']:
        passed=read(verify(ref));assert len(passed['rows'])==512
        for r in passed['rows']:
            rows.append(dict(arm=r['arm'],training_seed=r['training_seed'],sampling_seed=0,
                             motion_id=r['motion_id'],caption=examples[r['motion_id']],metrics=r['metrics']))
        populations.append(dict(arm=passed['arm'],training_seed=passed['training_seed'],sampling_seed=0,**passed['population']))
        evidence.append(ref)
    assert len(rows)==14336 and len(populations)==27
    for row in rows:by_source[row['motion_id']][row['arm']].append(row)
    for group in by_source.values():
        assert len(group['MDM'])==3 and len(group['absolute'])==len(group['controlnet'])==9
        assert len(group['simple_text_imu'])==len(group['simple_imu_only'])==3
    summary=[]
    live_summary={}
    for arm in ['GT','MDM','absolute','controlnet']+DIRECT:
        selected=[r for r in rows if r['arm']==arm]
        seeds=[None] if arm in ['GT','MDM'] else SEEDS
        metrics={}
        for key in sorted({k for r in selected for k in r['metrics']}):
            values=[]
            valid_mids=set()
            for seed in seeds:
                finite=[r for r in selected if r['training_seed']==seed and isinstance(r['metrics'].get(key),(int,float))]
                if finite:
                    values.append(float(np.mean([r['metrics'][key] for r in finite])))
                    valid_mids.update(r['motion_id'] for r in finite)
            metrics[key]=dict(mean=float(np.mean(values)) if values else None,
                              training_seed_std=float(np.std(values,ddof=1)) if len(values)>1 else None,
                              valid_sources=len(valid_mids),total_sources=512)
        summary.append(dict(arm=arm,sources=512,outputs=len(selected),metrics=metrics))
        if arm!='GT':live_summary[arm]=dict(clean=dict(samples=len(selected),sources=512,metrics=metrics))
    fid=dict(old['FID_summary'])
    for arm in DIRECT:
        ps=[p for p in populations if p['arm']==arm]
        fid[arm]={k:dict(mean=float(np.mean([p[k] for p in ps])),training_seed_std=float(np.std([p[k] for p in ps],ddof=1)))
                  for k in ['FID_512','Diversity_300']}
    effects=dict(old['effects'])
    for one,two in [('absolute','simple_text_imu'),('absolute','simple_imu_only'),('simple_text_imu','simple_imu_only')]:
        e={}
        for key in KEYS:
            delta=[float(np.mean([r['metrics'][key] for r in by_source[mid][one]])-
                         np.mean([r['metrics'][key] for r in by_source[mid][two]])) for mid in old['source_ids']]
            e[key]=dict(mean_difference=float(np.mean(delta)),source_bootstrap95CI=bootstrap_means(delta,seed=20261021),sources=512)
        effects[one+'-minus-'+two]=e
    page=html()
    write(OUT/'results.json',dict(status='completed_five_method_comparison_provisional',sources=512,
        source_ids=old['source_ids'],outputs=13824,rows=rows,summary=summary,effects=effects,
        training_seeds=SEEDS,sampling_seeds=old['sampling_seeds'],populations=populations,FID_summary=fid,
        deterministic_outputs=3072,sampled_outputs=10752,formal_test_admitted=False,annotation_review='pending',
        source_bootstrap_resamples=2000,source_bootstrap_seed=20261021,model_calls=0,training_updates=0))
    (OUT/'index.html').write_text(page,encoding='utf-8')
    live=read(OUT/'live.json');live.update(summary=live_summary,
        population_metrics={f"{p['arm']}-{p['training_seed'] or 0}-{p['sampling_seed']}":{k:p[k] for k in ['sources','FID_512','Diversity_300']} for p in populations})
    write(OUT/'live.json',live)
    write(OUT/'report_audit.json',dict(status='passed',results=artifact(OUT/'results.json'),page=artifact(OUT/'index.html'),
        generator=artifact(Path(__file__)),prior_report=artifact(FINAL/'completion_delivery.json'),numeric=artifact(DELIVERY/'numeric_delivery.json'),
        deterministic_passes=evidence,rows=14336,generated_outputs=10752,deterministic_outputs=3072,sources=512,
        populations=27,source_effects=6,pooled_FID_computed=False,fabricated_sampling_repeats=False,formal_test_admitted=False))
    print(json.dumps(dict(status='passed',rows=len(rows),FID_summary=fid)),flush=True)


if __name__=='__main__':main()
