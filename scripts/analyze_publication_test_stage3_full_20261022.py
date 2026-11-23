#!/usr/bin/env python3
"""Complete512-source report, three trained seeds, two sampling draws.

Each FID uses a complete512-source population. No model calls or tuning.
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
from publication_head_fid_verification import covariance_support_fid

RECOVERY=ROOT/'docs/itm_rework/protocol/publication_test_stage3_recovery_20261022_v2/plan.json'
STOP=ROOT/'outputs/itm_rework/protocol/publication_test_stage3_storage_stop_20261022_v1'
BASE=ROOT/'outputs/itm_rework/analysis/publication-test-main-20261021-v1'
FIRST=ROOT/'outputs/itm_rework/analysis/publication-test-main-stage1-results-20261021-v1'
OUT=ROOT/'outputs/itm_rework/analysis/publication-test-main-stage3-results-20261022-v1'
SEEDS=[20261012,20261013,20261014];SAMPLES=[20261112,20261113];ARMS=['GT','MDM','absolute','controlnet']
KEYS=['observed_relative_position_mean_m','observed_relative_velocity_RMSE_m_s','head_or_wrists_position_joint_proxy_m',
      'root_path_RMSE_m','matching_score','R_precision_top1_32candidate','jerk_absolute_m_s3','floor_penetration_mean_proxy_m']


def summarize_populations(populations):
    summary={}
    for arm in ['MDM','absolute','controlnet']:
        selected=[p for p in populations if p['arm']==arm];seeds=sorted({p['training_seed'] for p in selected},key=lambda s:s or 0)
        summary[arm]={}
        for key in ['FID_512','Diversity_300']:
            values=[float(np.mean([p[key] for p in selected if p['training_seed']==seed])) for seed in seeds]
            summary[arm][key]=dict(mean=float(np.mean(values)),training_seed_std=float(np.std(values,ddof=1)) if len(values)>1 else None)
    return summary


def population_metrics(plan,ids,records):
    assert len(records)==14 and len(ids)==512
    with np.load(verify(plan['semantic_reference'])) as z:
        assert z['ids'].tolist()==ids
        gt=z['gt'].astype(float)
    prior=ROOT/'outputs/itm_rework/analysis/publication-test-main-stage2-results-20261022-v1'
    old_audit=read(verify(read(prior/'completion_delivery.json')['numeric']))
    old={(r['arm'],r['training_seed']):r for r in old_audit['independent_FID']}
    cached=read(BASE/'population_metrics.json')['populations']
    rng=np.random.RandomState(20261213);a,b=[rng.choice(512,300,replace=False) for _ in range(2)]
    populations=[];checks=[]
    for pid,artifacts in sorted(records.items()):
        assert len(artifacts)==16
        arm,seed,sample=pid.split('-');seed=int(seed) or None;sample=int(sample);by_id={}
        for ref in artifacts:
            with np.load(verify(ref)) as z:
                for mid,embedding in zip(z['ids'].tolist(),z['motion']):
                    assert mid not in by_id
                    by_id[mid]=embedding.astype(float)
        assert set(by_id)==set(ids)
        motion=np.array([by_id[mid] for mid in ids]);value=cached[pid]
        if sample==20261112:
            check=dict(old[arm,seed],sampling_seed=sample,inherited_from_prior=artifact(prior/'completion_delivery.json'))
        else:
            independent,support=covariance_support_fid(gt,motion)
            check=dict(arm=arm,training_seed=seed,sampling_seed=sample,independent_FID=independent,**support)
        np.testing.assert_allclose(check['independent_FID'],value['FID_512'],atol=1e-7,rtol=0)
        div=float(np.linalg.norm(motion[a]-motion[b],axis=-1).mean())
        np.testing.assert_allclose(div,value['Diversity_300'],atol=2e-6,rtol=0)
        checks.append(check)
        populations.append(dict(arm=arm,training_seed=seed,sampling_seed=sample,sources=512,**{k:value[k] for k in ['FID_512','Diversity_300']}))
    return populations,checks


def main():
    if OUT.exists():raise FileExistsError('Append-only report identity')
    recovery=read(RECOVERY);plan=read(verify(recovery['scientific_plan']))
    delivery=read(BASE/'stage3_delivery.json');assert delivery['status']=='passed'
    assert read(verify(delivery['numeric']))['samples']==3584
    assert read(verify(delivery['browser']))['status']=='passed'
    inherited={j['id'] for j in plan['jobs'] if j['stage']==3}
    groups=[g for g in range(16) if {j['id'] for j in plan['jobs'] if j['stage']==3 and j['group']==g}<=inherited]
    assert groups==list(range(16))
    selected=[j for j in plan['jobs'] if j['stage']<=3 and j['group'] in groups]
    assert len(selected)==224
    chosen=set(i for j in selected for i in j['indices'])
    examples={r['motion_id']:r for i,r in enumerate(plan['examples']) if i in chosen};ids=list(examples)
    assert len(ids)==512 and len({r['source_group_id'] for r in examples.values()})==512
    evidence=[artifact(BASE/'stage3_delivery.json')]
    for stage in [1,2]:
        d=read(BASE/f'stage{stage}_delivery.json');assert d['status']=='passed'
        for k in ['numeric','browser']:assert read(verify(d[k]))['status']=='passed'
        evidence.append(artifact(BASE/f'stage{stage}_delivery.json'))
    assert read(verify(recovery['interruption_audit']))['inherited_stage3_scalar_replays']==88288
    first=read(verify(read(verify(read(FIRST/'completion_delivery.json')['numeric']))['results']))
    embedding_records=defaultdict(list)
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
        embedding_records[j['population']].append(index['embeddings'])
        archives.append(index['archive'])
    assert len(rows)==7168 and len(noise)==1024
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
        summary.append(dict(arm=arm,sources=512,outputs=len(group),metrics=metrics))
    effects={}
    for one,two in [('absolute','MDM'),('controlnet','MDM'),('controlnet','absolute')]:
        effects[one+'-minus-'+two]={}
        for key in KEYS:
            delta=[float(np.mean([r['metrics'][key] for r in by_source[mid][one]])-np.mean([r['metrics'][key] for r in by_source[mid][two]])) for mid in ids]
            effects[one+'-minus-'+two][key]=dict(mean_difference=float(np.mean(delta)),source_bootstrap95CI=bootstrap_means(delta,seed=20261021),sources=512)
    populations,fid_checks=population_metrics(plan,ids,embedding_records)
    fid_summary=summarize_populations(populations)
    OUT.mkdir()
    write(OUT/'results.json',dict(status='completed_three_training_seeds_two_sampling_draws_provisional',sources=512,source_ids=ids,source_groups=groups,
        outputs=7168,rows=rows,summary=summary,effects=effects,training_seeds=SEEDS,sampling_seeds=SAMPLES,
        source_bootstrap_resamples=2000,source_bootstrap_seed=20261021,recovery_plan=artifact(RECOVERY),scientific_plan=recovery['scientific_plan'],
        evidence=evidence,archives=archives,populations=populations,FID_summary=fid_summary,FID_reason='Each complete512-source population computed separately, then draws averaged per trained seed; no pooled FID.',
        formal_test_admitted=False,annotation_review='pending',model_calls=0,training_updates=0))
    (OUT/'index.html').write_text(HTML,encoding='utf-8')
    write(OUT/'audit.json',dict(status='passed',results=artifact(OUT/'results.json'),page=artifact(OUT/'index.html'),generator=artifact(Path(__file__)),
        sources=512,outputs=7168,displayed_rows=7680,complete_source_groups=16,paired_noise_groups=1024,CLIP_hashes_equal=True,
        inherited_stage3_scalar_replays=111104,scientific_evidence=evidence,source_selection_by_quality=False,
        independent_FID=fid_checks,pooled_FID_computed=False,total_verified_motion_quality_scalar_replays=222208,model_calls=0,formal_test_admitted=False))
    print(json.dumps(dict(status='passed',sources=512,outputs=7168,populations=len(populations),FID_summary=fid_summary),ensure_ascii=False),flush=True)


HTML=r'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>完整512来源 · 三训练种子与两次采样</title>
<style>body{font:15px/1.6 system-ui,sans-serif;background:#f6f8fa;color:#26354b;margin:22px;max-width:1450px}h1{font-size:24px}section{background:white;border:1px solid #dbe3ec;border-radius:8px;padding:18px;margin:18px 0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:right;white-space:nowrap;padding:8px;border-bottom:1px solid #e2e8f0}th:first-child,td:first-child{text-align:left}input,select,button{font:inherit;padding:5px;margin:4px}svg{width:100%;min-width:650px;max-height:450px}circle{opacity:.65;cursor:pointer}circle:hover{stroke:#111;stroke-width:2}a{color:#086f8c}iframe{width:100%;height:1000px;border:1px solid #ccd6df}#sources td:nth-child(3){white-space:normal;min-width:230px}#selected{background:#e8f4f7;padding:12px}</style>
<h1>完整512来源 · 三训练种子 × 两次采样</h1>
<p>阶段3及两段恢复的全部输出已通过完整数值与动作浏览器检查。相同512个独立来源、三控制训练种子、两次采样，共7168条生成输出全部保留，GT另列512条参考。第三次采样尚未补齐；人工语义待审、正式test尚未认证。模型、权重与采样参数未因test表现更改。</p>
<p><a href="/static/test-main-review.html" target="_blank" rel="noopener">实时恢复进度与动作</a> · <a href="/analysis-assets/publication-test-main-stage2-results-20261022-v1/index.html" target="_blank" rel="noopener">首次采样完整512来源及FID</a> · <a href="results.json">全部数值</a> · <a href="audit.json">核验回执</a></p>
<section><h2>共同来源定量表</h2><p>控制模型先在每个训练种子内平均两次采样，再报告三个训练种子的均值±SD。MDM两次采样取均值，不复制成三个训练种子。统计单位是512来源；FID与Diversity按十四个完整512来源群体分别计算，列在下表，不合并重复输出计算分布指标。人工语义仍待审、正式test未认证，关节误差与地面指标为代理。</p><div class="scroll" id="summary"></div></section>
<section><h2>完整512来源群体的生成指标</h2><p>每个群体均使用512来源；控制模型先在每训练种子内平均两次采样的群体指标，再报告三个训练种子的均值±SD。MDM为两次采样均值，未复制训练种子。Diversity用固定300对，不是条件Multimodality；低FID不能单独证明IMU控制或质量改善。</p><div class="scroll" id="fid-summary"></div><div class="scroll" id="fid-populations"></div></section>
<section><h2>来源配对差值</h2><p>每来源先平均全部已计划的训练／采样重复，再相减；512来源bootstrap2000次，种子20261021。区间以这些固定权重及两次采样为条件，不覆盖未来种子或末次采样的不确定性。不能将跨零称为等效。</p><div class="scroll" id="effects"></div></section>
<section><h2>逐来源取舍与动作</h2><p>每个所选训练／采样组合显示GT＋MDM＋绝对＋ControlNet式，共2048点；坐标范围始终用全部7680行固定。上方汇总不随选择改变。点击点或来源按钮可直接播放对应四方动作。</p>
<label>训练 <select id="seed"><option>20261012</option><option>20261013</option><option>20261014</option></select></label><label>采样 <select id="sample"><option>20261112</option><option>20261113</option></select></label><label>纵轴 <select id="y"><option value="matching_score">Matching↓</option><option value="jerk_absolute_m_s3">全身jerk</option><option value="floor_penetration_mean_proxy_m">穿透代理mm↓</option></select></label><p id="legend"></p><svg id="scatter" viewBox="0 0 1200 430"></svg>
<label>搜索ID／原文 <input id="search" placeholder="输入来源ID"></label><button id="reset">显示全部</button><p id="count"></p><p id="selected">点击任意来源查看动作；GT接触足速不等于生成接触检测，不以跳跃悬空作为失败。</p><div class="scroll" style="max-height:600px"><table id="sources"></table></div><div id="motion-wrap" hidden><iframe id="motion" title="所选来源及种子的四方动作"></iframe></div></section>
<script>'use strict';let data;const $=id=>document.getElementById(id),labels={GT:'GT参考',MDM:'MDM仅文本',absolute:'绝对编码',controlnet:'ControlNet式'},colors={GT:'#64748b',MDM:'#7c53ad',absolute:'#086f8c',controlnet:'#22a8bd'};
const cols=[['observed_relative_position_mean_m','头相对cm↓',100],['observed_relative_velocity_RMSE_m_s','头速度m/s↓',1],['head_or_wrists_position_joint_proxy_m','头世界m↓',1],['root_path_RMSE_m','根轨迹m↓',1],['matching_score','Matching↓',1],['R_precision_top1_32candidate','R@1↑',1],['jerk_absolute_m_s3','jerk',1],['floor_penetration_mean_proxy_m','穿透mm↓',1000]];
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),num=v=>Number(v).toFixed(4);function table(headers,rows){return '<table><thead><tr>'+headers.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
function visibleRows(){return data.rows.filter(r=>r.arm==='GT'||r.sampling_seed===Number($('sample').value)&&(r.arm==='MDM'||r.training_seed===Number($('seed').value)));}
function plot(){const k=$('y').value,f=k==='floor_penetration_mean_proxy_m'?1000:1,all=data.rows,x0=0,x1=Math.max(.01,...all.map(r=>r.metrics.observed_relative_position_mean_m*100)),y0=0,y1=Math.max(.01,...all.map(r=>r.metrics[k]*f)),x=v=>70+1090*v/x1,y=v=>375-325*v/y1,svg=$('scatter');svg.innerHTML=`<path d="M70 35 V375 H1160" fill="none" stroke="#94a3b8"/><text x="70" y="20">${esc($('y').selectedOptions[0].textContent)} (0–${num(y1)})</text><text x="420" y="420">头相对误差cm↓ (0–${num(x1)})</text>`;for(const r of visibleRows()){const c=document.createElementNS('http://www.w3.org/2000/svg','circle');c.setAttribute('cx',x(r.metrics.observed_relative_position_mean_m*100));c.setAttribute('cy',y(r.metrics[k]*f));c.setAttribute('r',3);c.setAttribute('fill',colors[r.arm]);c.dataset.mid=r.motion_id;const t=document.createElementNS(c.namespaceURI,'title');t.textContent=labels[r.arm]+' · '+r.motion_id+' · '+r.caption;c.append(t);c.onclick=()=>select(r.motion_id);svg.append(c);}}
function draw(){const q=$('search').value.trim().toLowerCase(),rows=visibleRows().filter(r=>(r.motion_id+' '+r.caption).toLowerCase().includes(q));$('count').textContent=rows.length+'行 / 当前组合2048行；完整数据7680行。';$('sources').innerHTML='<thead><tr>'+['方法','来源／动作','原始caption',...cols.map(c=>c[1])].map(s=>'<th>'+esc(s)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr><td>'+labels[r.arm]+'</td><td><button data-mid="'+r.motion_id+'">'+r.motion_id+'</button></td><td>'+esc(r.caption)+'</td>'+cols.map(([k,_,f])=>'<td>'+num(r.metrics[k]*f)+'</td>').join('')+'</tr>').join('')+'</tbody>';for(const b of $('sources').querySelectorAll('button'))b.onclick=()=>openMotion(b.dataset.mid);}
function select(mid){$('search').value=mid;draw();$('selected').replaceChildren(document.createTextNode(mid+' · 训练'+$('seed').value+'／采样'+$('sample').value+' '));const b=document.createElement('button');b.textContent='播放该来源';b.onclick=()=>openMotion(mid);$('selected').append(b);$('selected').scrollIntoView({block:'center',behavior:'smooth'});}
async function openMotion(mid){if(!data.source_ids.includes(mid))throw Error('Unknown source');$('motion-wrap').hidden=false;const frame=$('motion');if(!frame.getAttribute('src'))frame.src='/static/test-main-review.html';const until=Date.now()+30000;while(!frame.contentDocument?.body?.dataset.caseReady||!frame.contentDocument.getElementById('case')?.options.length){if(Date.now()>until)throw Error('动作页加载超时');await new Promise(r=>setTimeout(r,100));}const w=frame.contentWindow;for(const [id,v] of [['seed',$('seed').value],['sampling',$('sample').value],['case',mid]])w.document.getElementById(id).value=v;await w.loadCase();$('motion-wrap').scrollIntoView({block:'start',behavior:'smooth'});}
async function main(){const response=await fetch('results.json');if(!response.ok)throw Error('读取失败');data=await response.json();$('summary').innerHTML=table(['方法','来源数','输出数',...cols.map(c=>c[1])],data.summary.map(s=>[labels[s.arm],s.sources,s.outputs,...cols.map(([k,_,f])=>num(s.metrics[k].mean*f)+(s.metrics[k].training_seed_std==null?'':' ± '+num(s.metrics[k].training_seed_std*f)))]));$('fid-summary').innerHTML=table(['方法','FID512均值±训练SD↓','Diversity300均值±训练SD'],Object.entries(data.FID_summary).map(([arm,ms])=>[labels[arm],...['FID_512','Diversity_300'].map(k=>num(ms[k].mean)+(ms[k].training_seed_std==null?'':' ± '+num(ms[k].training_seed_std)))]));$('fid-populations').innerHTML=table(['方法','训练种子','采样种子','来源数','FID512↓','Diversity300'],data.populations.map(p=>[labels[p.arm],p.training_seed??'—',p.sampling_seed,p.sources,num(p.FID_512),num(p.Diversity_300)]));$('effects').innerHTML=table(['差值方向',...cols.map(c=>c[1]+' Δ[95%CI]')],Object.entries(data.effects).map(([name,v])=>[esc(name),...cols.map(([k,_,f])=>num(v[k].mean_difference*f)+' ['+v[k].source_bootstrap95CI.map(x=>num(x*f)).join(', ')+']')]));$('legend').innerHTML=Object.entries(labels).map(([a,l])=>'<span style="margin-right:18px;color:'+colors[a]+'">● '+l+'</span>').join('');plot();draw();document.body.dataset.ready='true';}
for(const id of ['seed','sample'])$(id).onchange=()=>{plot();draw();$('motion-wrap').hidden=true;$('selected').textContent='组合已切换，请选择来源播放。';};$('y').onchange=plot;$('search').oninput=draw;$('reset').onclick=()=>{$('search').value='';draw();};main().catch(e=>{console.error(e);$('count').textContent=e.message;});
</script></html>'''


if __name__=='__main__':main()
