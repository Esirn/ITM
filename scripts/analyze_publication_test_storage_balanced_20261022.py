#!/usr/bin/env python3
"""Balanced prefix of twelve frozen source groups, three trained seeds, two draws.

This384-source interim report excludes incomplete groups and contains no FID.
It never changes source selection, predictions, human review, or model settings.
"""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np

from itm.models.mdm_correction import ROOT,artifact,read,verify
from run_expanded_canonical_training import write
from run_publication_test_main import result
from publication_multimodality_metrics import bootstrap_means

RECOVERY=ROOT/'docs/itm_rework/protocol/publication_test_stage3_recovery_20261022_v1/plan.json'
STOP=ROOT/'outputs/itm_rework/protocol/publication_test_stage3_storage_stop_20261022_v1'
BASE=ROOT/'outputs/itm_rework/analysis/publication-test-main-20261021-v1'
FIRST=ROOT/'outputs/itm_rework/analysis/publication-test-main-stage1-results-20261021-v1'
OUT=ROOT/'outputs/itm_rework/analysis/publication-test-main-storage-balanced-20261022-v1'
SEEDS=[20261012,20261013,20261014];SAMPLES=[20261112,20261113];ARMS=['GT','MDM','absolute','controlnet']
KEYS=['observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s','head_or_wrists_position_joint_proxy_m',
      'root_path_RMSE_m','matching_score','R_precision_top1_32candidate','jerk_absolute_m_s3','floor_penetration_mean_proxy_m']


def main():
    if OUT.exists():raise FileExistsError('Append-only report identity')
    recovery=read(RECOVERY);plan=read(verify(recovery['scientific_plan']))
    stop=read(STOP/'audit.json');assert stop['status']=='passed'
    inherited=set(read(verify(stop['recovery_queue']))['completed_jobs'])
    groups=[g for g in range(16) if {j['id'] for j in plan['jobs'] if j['stage']==3 and j['group']==g}<=inherited]
    assert groups==list(range(12))
    selected=[j for j in plan['jobs'] if j['stage']<=3 and j['group'] in groups]
    assert len(selected)==168
    chosen=set(i for j in selected for i in j['indices'])
    examples={r['motion_id']:r for i,r in enumerate(plan['examples']) if i in chosen};ids=list(examples)
    assert len(ids)==384 and len({r['source_group_id'] for r in examples.values()})==384
    evidence=[artifact(STOP/'audit.json')]
    assert stop['cumulative_stage3_scalar_replays']==88288
    for stage in [1,2]:
        d=read(BASE/f'stage{stage}_delivery.json');assert d['status']=='passed'
        for k in ['numeric','browser']:assert read(verify(d[k]))['status']=='passed'
        evidence.append(artifact(BASE/f'stage{stage}_delivery.json'))
    assert read(verify(recovery['interruption_audit']))['scalar_replays']==62496
    first=read(verify(read(verify(read(FIRST/'completion_delivery.json')['numeric']))['results']))
    rows=[];archives=[];noise={};clip={};by_source=defaultdict(lambda:defaultdict(list))
    seen=set()
    for j in selected:
        index=read(BASE/'rows'/(j['id']+'.json'));passed=result(verify(index['archive']))
        for k in ['id','arm','training_seed','sampling_seed','indices','group']:assert passed[k]==j[k]
        assert len(passed['rows'])==32
        for r in passed['rows']:
            mid,arm,seed,sample=(r[k] for k in ['motion_id','arm','training_seed','sampling_seed'])
            key=(arm,seed,sample,mid);assert key not in seen;seen.add(key)
            assert r['input']==examples[mid]['input'] and not r['formal_test_admitted']
            nk=(mid,sample);nid=r['random_plans'][0]['random_plan_id']
            if nk in noise:assert noise[nk]==nid
            if mid in clip:assert clip[mid]==r['text_embedding_sha256']
            noise[nk]=nid;clip[mid]=r['text_embedding_sha256']
            rows.append(dict(arm=arm,training_seed=seed,sampling_seed=sample,motion_id=mid,caption=examples[mid]['caption'],metrics=r['metrics']))
            by_source[mid][arm].append(dict(metrics=r['metrics'],training_seed=seed,sampling_seed=sample))
        archives.append(index['archive'])
    assert len(rows)==5376 and len(noise)==768
    for mid,arms in by_source.items():
        assert len(arms['MDM'])==2 and len(arms['absolute'])==len(arms['controlnet'])==6
        for arm in ['absolute','controlnet']:
            assert {(r['training_seed'],r['sampling_seed']) for r in arms[arm]}=={(s,d) for s in SEEDS for d in SAMPLES}
    rows += [dict(arm='GT',training_seed=None,sampling_seed=None,motion_id=r['motion_id'],caption=r['caption'],metrics=r['metrics'])
             for r in first['per_source'] if r['arm']=='GT' and r['motion_id'] in examples]
    summary=[]
    for arm in ARMS:
        group=[r for r in rows if r['arm']==arm];seeds=SEEDS if arm in ['absolute','controlnet'] else [None]
        metrics={}
        for key in KEYS:
            values=[np.mean([r['metrics'][key] for r in group if r['training_seed']==s]) for s in seeds]
            metrics[key]=dict(mean=float(np.mean(values)),training_seed_std=float(np.std(values,ddof=1)) if len(values)>1 else None)
        summary.append(dict(arm=arm,sources=384,outputs=len(group),metrics=metrics))
    effects={}
    for one,two in [('absolute','MDM'),('controlnet','MDM'),('controlnet','absolute')]:
        effects[one+'-minus-'+two]={}
        for key in KEYS:
            delta=[float(np.mean([r['metrics'][key] for r in by_source[mid][one]])-np.mean([r['metrics'][key] for r in by_source[mid][two]])) for mid in ids]
            effects[one+'-minus-'+two][key]=dict(mean_difference=float(np.mean(delta)),source_bootstrap95CI=bootstrap_means(delta,seed=20261021),sources=384)
    OUT.mkdir()
    write(OUT/'results.json',dict(status='balanced_interim_prefix',sources=384,source_ids=ids,source_groups=groups,
        outputs=5376,rows=rows,summary=summary,effects=effects,training_seeds=SEEDS,sampling_seeds=SAMPLES,
        source_bootstrap_resamples=2000,source_bootstrap_seed=20261021,recovery_plan=artifact(RECOVERY),scientific_plan=recovery['scientific_plan'],
        evidence=evidence,archives=archives,FID=None,FID_reason='Frozen protocol requires complete512-source populations; no partial-cohort FID.',
        formal_test_admitted=False,annotation_review='pending',model_calls=0,training_updates=0))
    (OUT/'index.html').write_text(HTML,encoding='utf-8')
    write(OUT/'audit.json',dict(status='passed',results=artifact(OUT/'results.json'),page=artifact(OUT/'index.html'),generator=artifact(Path(__file__)),
        sources=384,outputs=5376,displayed_rows=5760,complete_source_groups=12,paired_noise_groups=768,CLIP_hashes_equal=True,
        inherited_stage3_scalar_replays=88288,scientific_evidence=evidence,source_selection_by_quality=False,
        no_partial_FID=True,model_calls=0,formal_test_admitted=False))
    print(json.dumps(dict(status='passed',sources=384,outputs=5376,summary=summary),ensure_ascii=False),flush=True)


HTML=r'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>磁盘停止后的第二次采样 · 前384来源共同结果</title>
<style>body{font:15px/1.6 system-ui,sans-serif;background:#f6f8fa;color:#26354b;margin:22px;max-width:1450px}h1{font-size:24px}section{background:white;border:1px solid #dbe3ec;border-radius:8px;padding:18px;margin:18px 0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:right;white-space:nowrap;padding:8px;border-bottom:1px solid #e2e8f0}th:first-child,td:first-child{text-align:left}input,select,button{font:inherit;padding:5px;margin:4px}svg{width:100%;min-width:650px;max-height:450px}circle{opacity:.65;cursor:pointer}circle:hover{stroke:#111;stroke-width:2}a{color:#086f8c}iframe{width:100%;height:1000px;border:1px solid #ccd6df}#sources td:nth-child(3){white-space:normal;min-width:230px}#selected{background:#e8f4f7;padding:12px}</style>
<h1>三训练种子 × 两次采样 · 前384来源共同结果</h1>
<p>第二次采样在2848/3584条处因磁盘预算检查停止，本页只取中断前已完整完成的前12个冻结检索组，共384来源。首次与第二次采样、三个训练种子均完整覆盖这些来源，5376条生成输出全部保留；GT另列384条参考。来源由原冻结顺序和完成范围决定，没有按生成效果挑选。本页不是512来源最终表，也不是三次采样结果。</p>
<p><a href="/static/test-main-review.html" target="_blank" rel="noopener">实时恢复进度与动作</a> · <a href="/analysis-assets/publication-test-main-stage2-results-20261022-v1/index.html" target="_blank" rel="noopener">首次采样完整512来源及FID</a> · <a href="results.json">全部数值</a> · <a href="audit.json">核验回执</a></p>
<section><h2>共同来源定量表</h2><p>控制模型先在每个训练种子内平均两次采样，再报告三个训练种子的均值±SD。MDM两次采样取均值，不复制成三个训练种子。统计单位是384来源；没有在部分来源上计算FID或Diversity。人工语义仍待审、正式test未认证，关节误差与地面指标为代理。</p><div class="scroll" id="summary"></div></section>
<section><h2>来源配对差值</h2><p>每来源先平均全部已计划的训练／采样重复，再相减；384来源bootstrap2000次，种子20261021。区间以这些固定权重及两次采样为条件，不覆盖未来种子或末次采样的不确定性。不能将跨零称为等效。</p><div class="scroll" id="effects"></div></section>
<section><h2>逐来源取舍与动作</h2><p>每个所选训练／采样组合显示GT＋MDM＋绝对＋ControlNet式，共1536点；坐标范围始终用全部5760行固定。上方汇总不随选择改变。点击点或来源按钮可直接播放对应四方动作。</p>
<label>训练 <select id="seed"><option>20261012</option><option>20261013</option><option>20261014</option></select></label><label>采样 <select id="sample"><option>20261112</option><option>20261113</option></select></label><label>纵轴 <select id="y"><option value="matching_score">Matching↓</option><option value="jerk_absolute_m_s3">全身jerk</option><option value="floor_penetration_mean_proxy_m">穿透代理mm↓</option></select></label><p id="legend"></p><svg id="scatter" viewBox="0 0 1200 430"></svg>
<label>搜索ID／原文 <input id="search" placeholder="输入来源ID"></label><button id="reset">显示全部</button><p id="count"></p><p id="selected">点击任意来源查看动作；GT接触足速不等于生成接触检测，不以跳跃悬空作为失败。</p><div class="scroll" style="max-height:600px"><table id="sources"></table></div><div id="motion-wrap" hidden><iframe id="motion" title="所选来源及种子的四方动作"></iframe></div></section>
<script>'use strict';let data;const $=id=>document.getElementById(id),labels={GT:'GT参考',MDM:'MDM仅文本',absolute:'绝对编码',controlnet:'ControlNet式'},colors={GT:'#64748b',MDM:'#7c53ad',absolute:'#086f8c',controlnet:'#22a8bd'};
const cols=[['observed_relative_position_mean_m','头相对cm↓',100],['observed_relative_velocity_RMSE_m_s','头速度m/s↓',1],['head_or_wrists_position_joint_proxy_m','头世界m↓',1],['root_path_RMSE_m','根轨迹m↓',1],['matching_score','Matching↓',1],['R_precision_top1_32candidate','R@1↑',1],['jerk_absolute_m_s3','jerk',1],['floor_penetration_mean_proxy_m','穿透mm↓',1000]];
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),num=v=>Number(v).toFixed(4);function table(headers,rows){return '<table><thead><tr>'+headers.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
function visibleRows(){return data.rows.filter(r=>r.arm==='GT'||r.sampling_seed===Number($('sample').value)&&(r.arm==='MDM'||r.training_seed===Number($('seed').value)));}
function plot(){const k=$('y').value,f=k==='floor_penetration_mean_proxy_m'?1000:1,all=data.rows,x0=0,x1=Math.max(.01,...all.map(r=>r.metrics.observed_relative_position_mean_m*100)),y0=0,y1=Math.max(.01,...all.map(r=>r.metrics[k]*f)),x=v=>70+1090*v/x1,y=v=>375-325*v/y1,svg=$('scatter');svg.innerHTML=`<path d="M70 35 V375 H1160" fill="none" stroke="#94a3b8"/><text x="70" y="20">${esc($('y').selectedOptions[0].textContent)} (0–${num(y1)})</text><text x="420" y="420">头相对误差cm↓ (0–${num(x1)})</text>`;for(const r of visibleRows()){const c=document.createElementNS('http://www.w3.org/2000/svg','circle');c.setAttribute('cx',x(r.metrics.observed_relative_position_mean_m*100));c.setAttribute('cy',y(r.metrics[k]*f));c.setAttribute('r',3);c.setAttribute('fill',colors[r.arm]);c.dataset.mid=r.motion_id;const t=document.createElementNS(c.namespaceURI,'title');t.textContent=labels[r.arm]+' · '+r.motion_id+' · '+r.caption;c.append(t);c.onclick=()=>select(r.motion_id);svg.append(c);}}
function draw(){const q=$('search').value.trim().toLowerCase(),rows=visibleRows().filter(r=>(r.motion_id+' '+r.caption).toLowerCase().includes(q));$('count').textContent=rows.length+'行 / 当前组合1536行；完整数据5760行。';$('sources').innerHTML='<thead><tr>'+['方法','来源／动作','原始caption',...cols.map(c=>c[1])].map(s=>'<th>'+esc(s)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr><td>'+labels[r.arm]+'</td><td><button data-mid="'+r.motion_id+'">'+r.motion_id+'</button></td><td>'+esc(r.caption)+'</td>'+cols.map(([k,_,f])=>'<td>'+num(r.metrics[k]*f)+'</td>').join('')+'</tr>').join('')+'</tbody>';for(const b of $('sources').querySelectorAll('button'))b.onclick=()=>openMotion(b.dataset.mid);}
function select(mid){$('search').value=mid;draw();$('selected').replaceChildren(document.createTextNode(mid+' · 训练'+$('seed').value+'／采样'+$('sample').value+' '));const b=document.createElement('button');b.textContent='播放该来源';b.onclick=()=>openMotion(mid);$('selected').append(b);$('selected').scrollIntoView({block:'center',behavior:'smooth'});}
async function openMotion(mid){if(!data.source_ids.includes(mid))throw Error('Unknown source');$('motion-wrap').hidden=false;const frame=$('motion');if(!frame.getAttribute('src'))frame.src='/static/test-main-review.html';const until=Date.now()+30000;while(!frame.contentDocument?.body?.dataset.caseReady||!frame.contentDocument.getElementById('case')?.options.length){if(Date.now()>until)throw Error('动作页加载超时');await new Promise(r=>setTimeout(r,100));}const w=frame.contentWindow;for(const [id,v] of [['seed',$('seed').value],['sampling',$('sample').value],['case',mid]])w.document.getElementById(id).value=v;await w.loadCase();$('motion-wrap').scrollIntoView({block:'start',behavior:'smooth'});}
async function main(){const response=await fetch('results.json');if(!response.ok)throw Error('读取失败');data=await response.json();$('summary').innerHTML=table(['方法','来源数','输出数',...cols.map(c=>c[1])],data.summary.map(s=>[labels[s.arm],s.sources,s.outputs,...cols.map(([k,_,f])=>num(s.metrics[k].mean*f)+(s.metrics[k].training_seed_std==null?'':' ± '+num(s.metrics[k].training_seed_std*f)))]));$('effects').innerHTML=table(['差值方向',...cols.map(c=>c[1]+' Δ[95%CI]')],Object.entries(data.effects).map(([name,v])=>[esc(name),...cols.map(([k,_,f])=>num(v[k].mean_difference*f)+' ['+v[k].source_bootstrap95CI.map(x=>num(x*f)).join(', ')+']')]));$('legend').innerHTML=Object.entries(labels).map(([a,l])=>'<span style="margin-right:18px;color:'+colors[a]+'">● '+l+'</span>').join('');plot();draw();document.body.dataset.ready='true';}
for(const id of ['seed','sample'])$(id).onchange=()=>{plot();draw();$('motion-wrap').hidden=true;$('selected').textContent='组合已切换，请选择来源播放。';};$('y').onchange=plot;$('search').oninput=draw;$('reset').onclick=()=>{$('search').value='';draw();};main().catch(e=>{console.error(e);$('count').textContent=e.message;});
</script></html>'''


if __name__=='__main__':main()
