#!/usr/bin/env python3
"""First resumed group: same32 sources, one trained seed and one sampling draw."""
from pathlib import Path
import numpy as np
from itm.models.mdm_correction import ROOT,artifact,read,verify
from run_expanded_canonical_training import write
from run_publication_test_main import result
from analyze_publication_test_storage_balanced_20261022 import HTML,KEYS

BASE=ROOT/'outputs/itm_rework/analysis/publication-test-main-20261021-v1'
DELIVERY=ROOT/'outputs/itm_rework/protocol/publication_test_stage3_recovery_20261022_v2'
OUT=ROOT/'outputs/itm_rework/analysis/publication-test-main-recovery-v2-first-20261022-v1'


def page():
    html=HTML.replace('384','32').replace('5376','96').replace('5760','128').replace('1536','128')
    a=html.index('<title>');b=html.index('</title>',a)+8
    html=html[:a]+'<title>恢复v2 · 首32来源核验</title>'+html[b:]
    a=html.index('<h1>');b=html.index('</h1>',a)+5
    html=html[:a]+'<h1>恢复v2首组 · 同32来源四方对照</h1>'+html[b:]
    a=html.index('<p>第二次采样在');b=html.index('</p>',a)+4
    html=html[:a]+'<p>本页只报告恢复v2的首个预定32来源组。训练20261013／采样20261113，GT、MDM仅文本、绝对编码及新生成的ControlNet式输出使用相同来源与采样噪声，三方法共96条输出；GT另列32条参考。该组按原剩余任务顺序确定，不按效果挑选。它只作恢复核验，不代替完整512来源或三训练种子×三采样结论。</p>'+html[b:]
    a=html.index('<p>控制模型先');b=html.index('</p>',a)+4
    html=html[:a]+'<p>每方法相同32来源，一次训练种子／一次采样，只列均值。保留全部输出，无最佳样本挑选，不在此部分来源上计算FID或Diversity。人工语义仍待审、正式test尚未认证。</p>'+html[b:]
    a=html.index('<section><h2>来源配对差值');b=html.index('</section>',a)+10
    html=html[:a]+'<section><h2>技术核验范围</h2><p>新32条完成992项运动／质量标量重算和64个动作视图检查；复用的MDM及绝对编码来自已有完整通过的任务。</p><div id="effects"></div></section>'+html[b:]
    html=html.replace('<select id="seed"><option>20261012</option><option>20261013</option><option>20261014</option></select>','<select id="seed"><option>20261013</option></select>')
    html=html.replace('<select id="sample"><option>20261112</option><option>20261113</option></select>','<select id="sample"><option>20261113</option></select>')
    a=html.index("$('effects').innerHTML=");b=html.index("$('legend').innerHTML=",a)
    html=html[:a]+"$('effects').textContent='本组仅报告核验均值，不据此判断方法优劣。';"+html[b:]
    return html


def main():
    if OUT.exists():raise FileExistsError('Append-only first-group presentation')
    first=read(DELIVERY/'first_delivery.json');assert first['status']=='passed'
    for k in ['numeric','browser']:assert read(verify(first[k]))['status']=='passed'
    recovery_path=ROOT/'docs/itm_rework/protocol/publication_test_stage3_recovery_20261022_v2/plan.json'
    recovery=read(recovery_path);plan=read(verify(recovery['scientific_plan']));target=recovery['pending_jobs'][0]
    assert target['id']=='controlnet-20261013-20261113--group12'
    ids=recovery['first_job_sources'];assert len(ids)==32
    chosen=[j for j in plan['jobs'] if j['stage']==3 and j['group']==target['group'] and (j['arm']=='MDM' or j['training_seed']==20261013)]
    assert len(chosen)==3
    examples={r['motion_id']:r for r in plan['examples']};rows=[];noise={};clip={};archives=[]
    for j in chosen:
        index=read(BASE/'rows'/(j['id']+'.json'));p=result(verify(index['archive']));assert p['id']==j['id']
        assert [r['motion_id'] for r in p['rows']]==ids
        for r in p['rows']:
            mid=r['motion_id'];verify(r['source']);assert r['input']==examples[mid]['input'] and not r['formal_test_admitted']
            nid=r['random_plans'][0]['random_plan_id']
            if mid in noise:assert noise[mid]==nid and clip[mid]==r['text_embedding_sha256']
            noise[mid]=nid;clip[mid]=r['text_embedding_sha256']
            rows.append(dict(arm=r['arm'],training_seed=r['training_seed'],sampling_seed=r['sampling_seed'],motion_id=mid,caption=examples[mid]['caption'],metrics=r['metrics']))
        archives.append(index['archive'])
    prior=ROOT/'outputs/itm_rework/analysis/publication-test-main-stage1-results-20261021-v1'
    old=read(verify(read(verify(read(prior/'completion_delivery.json')['numeric']))['results']))
    rows += [dict(arm='GT',training_seed=None,sampling_seed=None,motion_id=r['motion_id'],caption=r['caption'],metrics=r['metrics'])
             for r in old['per_source'] if r['arm']=='GT' and r['motion_id'] in ids]
    assert len(rows)==128 and len(noise)==32
    summary=[dict(arm=arm,sources=32,outputs=32,metrics={k:dict(mean=float(np.mean([r['metrics'][k] for r in rows if r['arm']==arm])),training_seed_std=None) for k in KEYS})
             for arm in ['GT','MDM','absolute','controlnet']]
    OUT.mkdir()
    write(OUT/'results.json',dict(status='first_resumed_group_provisional',sources=32,outputs=96,source_ids=ids,rows=rows,summary=summary,
        recovery_plan=artifact(recovery_path),first_delivery=artifact(DELIVERY/'first_delivery.json'),archives=archives,
        sampling_seed=20261113,training_seed=20261013,formal_test_admitted=False,model_calls=0))
    (OUT/'index.html').write_text(page(),encoding='utf-8')
    write(OUT/'audit.json',dict(status='passed',results=artifact(OUT/'results.json'),page=artifact(OUT/'index.html'),generator=artifact(Path(__file__)),
        template=artifact(ROOT/'scripts/analyze_publication_test_storage_balanced_20261022.py'),first_delivery=artifact(DELIVERY/'first_delivery.json'),
        sources=32,outputs=96,rows=128,paired_noise_groups=32,CLIP_hashes_equal=True,source_selection_by_quality=False,model_calls=0,formal_test_admitted=False))
    print(dict(status='passed',sources=32,outputs=96),flush=True)


if __name__=='__main__':main()
