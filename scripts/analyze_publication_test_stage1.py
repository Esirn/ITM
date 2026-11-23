#!/usr/bin/env python3
"""Append-only, common-512-source report for the completed first test stage.

Consumes existing predictions only. Does not change the frozen run or admission.
"""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from itm.models.mdm_correction import ROOT, artifact, read, verify
from publication_head_full_metrics import retrieval_scores
from publication_head_fid_verification import covariance_support_fid
from publication_multimodality_metrics import bootstrap_means
from publication_robustness import motion_metrics
from run_expanded_canonical_training import write
from run_publication_test_main import load_item

BASE = ROOT / 'outputs/itm_rework/analysis/publication-test-main-20261021-v1'
OUT = ROOT / 'outputs/itm_rework/analysis/publication-test-main-stage1-results-20261021-v1'
PLAN = ROOT / 'docs/itm_rework/protocol/publication_test_main_20261021_v1/plan.json'
ARMS = ['GT', 'MDM', 'absolute', 'controlnet']
EFFECT_KEYS = ['observed_relative_position_mean_m', 'observed_relative_velocity_RMSE_m_s',
               'head_or_wrists_position_joint_proxy_m', 'root_relative_MPJPE_m', 'root_path_RMSE_m',
               'matching_score', 'R_precision_top1_32candidate', 'jerk_absolute_m_s3',
               'floor_penetration_mean_proxy_m']


def main():
    if OUT.exists():
        raise FileExistsError('Append-only presentation requires a fresh identity')
    plan = read(PLAN)
    assert artifact(PLAN)['sha256'] == '742ccbd5cff6ae6821af64bddcd6c287f2f10b6913685d184ff876f8d1a603ff'
    delivery = read(BASE / 'stage1_delivery.json')
    for name in ['numeric', 'browser']:
        assert read(verify(delivery[name]))['status'] == 'passed'
    numeric, browser = [read(verify(delivery[k])) for k in ['numeric', 'browser']]
    assert numeric['samples'] == 1536 and numeric['scalar_replays'] == 47616
    assert browser['source_views'] == 512 and browser['panels_per_view'] == 4
    run = ROOT / 'outputs/itm_rework/method/publication_test_main_authorized_20261021_v1/stage1/queue_status.json'
    assert read(run)['status'] == 'completed'
    jobs = [j for j in plan['jobs'] if j['stage'] == 1]
    assert set(read(run)['completed_jobs']) == {j['id'] for j in jobs}
    examples = {r['motion_id']: r for r in plan['examples']}
    ids = list(examples)
    assert len(ids) == len({r['source_group_id'] for r in examples.values()}) == 512
    with np.load(verify(plan['semantic_reference'])) as z:
        gt = z['gt'].astype(float)
        gt_text = z['text'].astype(float)
    refs = {r['motion_id']: r for r in read(PLAN.parent / 'GT_semantic_audit.json')['rows']}
    index = {mid: i for i, mid in enumerate(ids)}
    table, embeddings, noise, clip, artifacts = {}, defaultdict(dict), {}, {}, []
    retrieval_checks = 0
    for job in jobs:
        path = BASE / 'rows' / (job['id'] + '.json')
        p = read(path)
        for key in ['id', 'arm', 'training_seed', 'sampling_seed', 'indices', 'population', 'stage']:
            assert p[key] == job[key]
        verify(p['archive'])
        with np.load(verify(p['embeddings'])) as z:
            mids, text, emb = z['ids'].tolist(), z['text'], z['motion']
        assert mids == [ids[i] for i in job['indices']]
        np.testing.assert_allclose(text, gt_text[job['indices']], atol=2e-5, rtol=0)
        matching, ranks = retrieval_scores(text, emb, [dict(candidates=list(range(32)), query_count=32)])
        assert len(p['rows']) == 32
        for i, row in enumerate(p['rows']):
            mid, arm = row['motion_id'], row['arm']
            assert mid == mids[i] and row['input'] == examples[mid]['input']
            assert row['training_seed'] == (None if arm == 'MDM' else 20261012)
            assert row['sampling_seed'] == 20261112 and not row['formal_test_admitted']
            np.testing.assert_allclose(row['metrics']['matching_score'], matching[i], atol=1e-10, rtol=1e-10)
            assert row['metrics']['retrieval_rank_32candidate'] == ranks[i]
            for k in [1, 2, 3]:
                assert row['metrics'][f'R_precision_top{k}_32candidate'] == float(ranks[i] <= k)
            retrieval_checks += 5
            if mid in noise:
                assert noise[mid] == row['random_plan_id'] and clip[mid] == row['text_embedding_sha256']
            noise[mid], clip[mid] = row['random_plan_id'], row['text_embedding_sha256']
            assert (arm, mid) not in table
            table[arm, mid] = row['metrics']
            embeddings[arm][mid] = emb[i].astype(float)
        artifacts.append(dict(rows=artifact(path), archive=p['archive'], embeddings=p['embeddings']))
    assert len(table) == 1536 and len(noise) == 512
    dataset = read(verify(plan['dataset']))
    mean, std = [np.load(verify(dataset[k])).astype(np.float32) for k in ['motion_mean', 'motion_std']]
    for mid in ids:
        item = load_item(examples[mid])
        m = motion_metrics(item['gt'], item, mean, std)
        m.update(matching_score=refs[mid]['matching_score'], retrieval_rank_32candidate=refs[mid]['rank'])
        m.update({f'R_precision_top{k}_32candidate': float(refs[mid]['rank'] <= k) for k in [1, 2, 3]})
        table['GT', mid] = m
    populations = {a: np.array([embeddings[a][mid] for mid in ids]) for a in ARMS[1:]}
    populations['GT'] = gt
    population_ids = {'MDM': 'MDM-0-20261112', 'absolute': 'absolute-20261012-20261112',
                      'controlnet': 'controlnet-20261012-20261112'}
    # Recompute independently from covariance supports, rather than the runner's
    # rectangular low-rank cross-product implementation.
    original_populations = read(BASE / 'population_metrics.json')['populations']
    rng = np.random.RandomState(20261213)
    a, b = [rng.choice(512, 300, replace=False) for _ in range(2)]
    summary, fid_checks = [], []
    for arm in ARMS:
        metrics = {}
        for key in table[arm, ids[0]]:
            values = [table[arm, mid][key] for mid in ids if table[arm, mid][key] is not None]
            metrics[key] = dict(mean=float(np.mean(values)) if values else None, valid_sources=len(values))
        div = float(np.linalg.norm(populations[arm][a] - populations[arm][b], axis=-1).mean())
        if arm == 'GT':
            fid = 0.
        else:
            fid, support = covariance_support_fid(gt, populations[arm])
            original = original_populations[population_ids[arm]]
            np.testing.assert_allclose(fid, original['FID_512'], atol=1e-7, rtol=0)
            np.testing.assert_allclose(div, original['Diversity_300'], atol=2e-6, rtol=0)
            fid_checks.append(dict(arm=arm, independent_FID=fid, original=original, **support))
            fid = original['FID_512']
        summary.append(dict(arm=arm, sources=512, metrics=metrics, FID_512=fid, Diversity_300=div))
    effects = {}
    for first, second in [('absolute', 'MDM'), ('controlnet', 'MDM'), ('controlnet', 'absolute')]:
        effects[first + '-minus-' + second] = {}
        for key in EFFECT_KEYS:
            delta = np.array([table[first, mid][key] - table[second, mid][key] for mid in ids])
            effects[first + '-minus-' + second][key] = dict(mean_difference=float(delta.mean()),
                source_bootstrap95CI=bootstrap_means(delta, seed=20261021), sources=512)
    covariance = np.cov(gt, rowvar=False)
    values, vectors = np.linalg.eigh(covariance)
    basis = vectors[:, -2:][:, ::-1].copy()
    for col in range(2):
        basis[:, col] *= 1 if basis[np.abs(basis[:, col]).argmax(), col] >= 0 else -1
    projection = {arm: ((emb - gt.mean(0)) @ basis).tolist() for arm, emb in populations.items()}
    variance = (values[-2:][::-1] / values.sum()).tolist()
    rows = [dict(arm=arm, motion_id=mid, caption=examples[mid]['caption'],
                 source_group_id=examples[mid]['source_group_id'], CLIP_truncated=examples[mid]['CLIP_truncated'],
                 metrics=table[arm, mid], embedding2d=projection[arm][index[mid]]) for arm in ARMS for mid in ids]
    OUT.mkdir()
    data = dict(status='completed_first_stage_provisional', sources=512, outputs=1536,
        training_seed=20261012, sampling_seed=20261112, source_ids=ids, summary=summary,
        effects=effects, source_bootstrap_resamples=2000, source_bootstrap_seed=20261021,
        per_source=rows, PCA=dict(fit='GT only; all512 sources, no selection', explained_variance=variance),
        CLIP_truncated_sources=sum(r['CLIP_truncated'] for r in examples.values()),
        plan=artifact(PLAN), stage1_delivery=artifact(BASE / 'stage1_delivery.json'),
        stage1_queue=artifact(run), input_artifacts=artifacts, formal_test_admitted=False,
        annotation_review='pending', model_calls=0, training_updates=0)
    write(OUT / 'results.json', data)
    (OUT / 'index.html').write_text(HTML, encoding='utf-8')
    write(OUT / 'audit.json', dict(status='passed', plan=artifact(PLAN), results=artifact(OUT / 'results.json'),
        page=artifact(OUT / 'index.html'), generator=artifact(Path(__file__)),
        stage1_numeric=delivery['numeric'], stage1_browser=delivery['browser'],
        inherited_kinetic_scalar_replays=47616, new_retrieval_scalar_replays=retrieval_checks,
        sources=512, outputs=1536, displayed_rows=2048, paired_noise_groups=len(noise),
        CLIP_hashes_equal=True, independent_FID=fid_checks, model_calls=0, formal_test_admitted=False))
    print(json.dumps(dict(status='passed',sources=512,outputs=1536,retrieval_replays=retrieval_checks,
                         independent_FID=[(r['arm'],r['independent_FID']) for r in fid_checks]),ensure_ascii=False), flush=True)


HTML = r'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>512来源 · 阶段1共同结果</title><style>
body{font:15px/1.6 system-ui,sans-serif;color:#253349;background:#f6f8fa;margin:0;padding:22px;max-width:1450px}h1{font-size:25px}h2{font-size:20px}section{background:white;border:1px solid #dce2ea;border-radius:9px;padding:18px;margin:18px 0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:right;border-bottom:1px solid #e4e8ee;padding:7px;white-space:nowrap}th:first-child,td:first-child{text-align:left}a{color:#086f8c}input,select,button{font:inherit;padding:5px;margin:4px}svg{width:100%;min-width:650px;max-height:450px}circle{cursor:pointer;opacity:.65}circle:hover{opacity:1;stroke:#111;stroke-width:2}small{color:#536173}.legend span{margin-right:18px}#selected{padding:10px;background:#e8f4f7}iframe{width:100%;height:1000px;border:1px solid #ccd6df}#source-table td:nth-child(3){white-space:normal;min-width:230px;max-width:430px}.axis{font-size:13px;fill:#475569}
</style><h1>512来源 · 首训练种子与首采样共同结果</h1>
<p>同一512个独立来源，训练20261012／采样20261112。三方法共1536条输出全部保留；GT另列参考。当前为阶段1初步结果，完整三训练种子×三采样仍在推进，人工文本／动作一致性待审，正式test尚未认证。论文与模型保持当前版本。</p>
<p><a href="/static/test-main-review.html" target="_blank" rel="noopener">实时动作页</a> · <a href="results.json">完整数值及来源身份</a> · <a href="audit.json">核验回执</a> · <a href="/static/test-data-review.html" target="_blank" rel="noopener">标注与原始数据</a></p>
<section><h2>控制、生成与质量共同表</h2><p>每方法相同512来源；FID用完整512条嵌入计算。Diversity用固定300对，不是固定条件的Multimodality。↓表示较低；jerk结合GT参考理解。配对姿态／轨迹误差不是唯一正确动作的判定。</p><div class="scroll" id="summary"></div><p id="scope"></p><small>头部与接触均为关节代理，尚未验证传感器安装点恢复闭环。足速使用GT接触帧，覆盖率不表示生成动作实际接触；不能据此认证无悬空。无接触来源的足速显示缺失，并列有效来源数。跳跃不按悬空失败处理。</small></section>
<section><h2>来源配对变化</h2><p>先在同来源相减，再对512来源做2000次bootstrap（种子20261021）；区间只反映当前一个训练种子／一次采样的来源变异，未包含训练与采样重复的不确定性。不对FID作逐来源差值或下方区间。</p><div class="scroll" id="effects"></div></section>
<section><h2>每条输出的控制与生成取舍</h2><p>横轴头部相对误差cm；纵轴可切换。点击任意点查看来源，不筛除大误差或质量较差样本。每个点对应一个来源的一次输出。</p><div class="legend" id="legend"></div><label>纵轴 <select id="y"><option value="matching_score">Matching↓</option><option value="jerk_absolute_m_s3">全身jerk</option><option value="floor_penetration_mean_proxy_m">地面穿透代理mm↓</option></select></label><svg id="scatter" viewBox="0 0 1200 430" aria-label="控制与生成取舍散点"></svg></section>
<section><h2>共同动作嵌入分布</h2><p>仅用512条GT拟合PCA，再投影全部三方法；坐标和来源一致，未按效果选点。FID在完整512维上比较均值与协方差，二维图只提供直观线索，不等于FID计算，也不评价单条文本或IMU拟合。</p><p id="variance"></p><svg id="embedding" viewBox="0 0 1200 430" aria-label="共同GT PCA嵌入"></svg></section>
<section><h2>逐来源数值与动作</h2><label>搜索ID／原文 <input id="search" placeholder="例如003954"></label><button id="reset">显示全部</button><p id="selected">点击散点或来源行，再查看对应动作。</p><p id="row-count"></p><div class="scroll" style="max-height:620px"><table id="source-table"></table></div><div id="motion-wrap" hidden><p>嵌入下方的原动作页固定到当前来源、训练20261012／采样20261112；可直接播放。</p><iframe id="motion" title="当前来源四方动作"></iframe></div></section>
<script>
'use strict';let data;const $=id=>document.getElementById(id),labels={GT:'GT参考',MDM:'MDM仅文本',absolute:'绝对编码',controlnet:'ControlNet式'},colors={GT:'#64748b',MDM:'#7c53ad',absolute:'#086f8c',controlnet:'#aa4d2a'};
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const num=(v,n=4)=>v==null?'缺失':Number(v).toFixed(n);
const cols=[['observed_relative_position_mean_m','头相对cm↓',100],['observed_relative_velocity_RMSE_m_s','头速度m/s↓',1],['head_or_wrists_position_joint_proxy_m','头世界m↓',1],['root_relative_MPJPE_m','全身相对MPJPE·m↓',1],['root_path_RMSE_m','根轨迹m↓',1],['matching_score','Matching↓',1],['R_precision_top1_32candidate','R@1↑',1],['R_precision_top2_32candidate','R@2↑',1],['R_precision_top3_32candidate','R@3↑',1],['jerk_absolute_m_s3','jerk',1],['floor_penetration_mean_proxy_m','穿透mm↓',1000],['GT_contact_horizontal_speed_proxy_m_s','GT接触帧足速m/s',1],['GT_contact_coverage','GT接触覆盖率',1]];
function table(headers,rows){return '<table><thead><tr>'+headers.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';}
function axes(svg,points,xlabel,ylabel){const xs=points.map(p=>p.x),ys=points.map(p=>p.y),x0=Math.min(0,...xs),y0=Math.min(0,...ys),x1=Math.max(.001,...xs),y1=Math.max(.001,...ys);const x=v=>70+1090*(v-x0)/(x1-x0),y=v=>375-325*(v-y0)/(y1-y0);svg.innerHTML=`<path d="M70 35 V375 H1160" fill="none" stroke="#94a3b8"/><text class="axis" x="75" y="20">${esc(ylabel)} (${num(y0,2)}–${num(y1,2)})</text><text class="axis" x="430" y="420">${esc(xlabel)} (${num(x0,2)}–${num(x1,2)})</text>`;return {x,y};}
function plot(id,points,xlabel,ylabel){const svg=$(id),fit=axes(svg,points,xlabel,ylabel);for(const p of points){const c=document.createElementNS('http://www.w3.org/2000/svg','circle');c.setAttribute('cx',fit.x(p.x));c.setAttribute('cy',fit.y(p.y));c.setAttribute('r',p.row.arm==='GT'?2.3:3);c.setAttribute('fill',colors[p.row.arm]);c.dataset.mid=p.row.motion_id;c.dataset.arm=p.row.arm;const t=document.createElementNS(c.namespaceURI,'title');t.textContent=`${labels[p.row.arm]} · ${p.row.motion_id}\n${p.row.caption}\nx=${num(p.x)} y=${num(p.y)}`;c.append(t);c.onclick=()=>select(p.row.motion_id);svg.append(c);}}
function plots(){const k=$('y').value,factor=k==='floor_penetration_mean_proxy_m'?1000:1;plot('scatter',data.per_source.map(row=>({row,x:row.metrics.observed_relative_position_mean_m*100,y:row.metrics[k]*factor})),'头部相对误差cm↓',$('y').selectedOptions[0].textContent);plot('embedding',data.per_source.map(row=>({row,x:row.embedding2d[0],y:row.embedding2d[1]})),'GT PC1','GT PC2');}
function draw(){const q=$('search').value.trim().toLowerCase(),rows=data.per_source.filter(r=>(r.motion_id+' '+r.caption).toLowerCase().includes(q));$('row-count').textContent=`${rows.length}行 / 2048行（512来源×GT及三方法）；当前搜索仅影响表格，散点保留全部来源。`;$('source-table').innerHTML='<thead><tr>'+['方法','来源／动作','原始caption',...cols.map(c=>c[1])].map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr><td>'+labels[r.arm]+'</td><td><button data-mid="'+r.motion_id+'">'+r.motion_id+'</button></td><td>'+esc(r.caption)+(r.CLIP_truncated?' [CLIP截断]':'')+'</td>'+cols.map(([k,_,f])=>'<td>'+num(r.metrics[k]==null?null:r.metrics[k]*f)+'</td>').join('')+'</tr>').join('')+'</tbody>';for(const b of $('source-table').querySelectorAll('button'))b.onclick=()=>openMotion(b.dataset.mid);}
function select(mid){$('search').value=mid;draw();$('selected').replaceChildren(document.createTextNode(mid+' · 训练20261012／采样20261112 '));const b=document.createElement('button');b.textContent='播放此来源动作';b.onclick=()=>openMotion(mid);$('selected').append(b);$('selected').scrollIntoView({block:'center',behavior:'smooth'});}
async function openMotion(mid){if(!data.source_ids.includes(mid))throw Error('Unknown source');$('motion-wrap').hidden=false;const frame=$('motion');if(!frame.getAttribute('src'))frame.src='/static/test-main-review.html';const until=Date.now()+30000;while(!frame.contentDocument?.body?.dataset?.caseReady||!frame.contentDocument.getElementById('case')?.options.length){if(Date.now()>until)throw Error('动作页加载超时');await new Promise(r=>setTimeout(r,100));}const w=frame.contentWindow;for(const [id,v] of [['seed','20261012'],['sampling','20261112'],['case',mid]])w.document.getElementById(id).value=v;await w.loadCase();$('motion-wrap').scrollIntoView({block:'start',behavior:'smooth'});document.body.dataset.motionSource=mid;}
async function main(){const r=await fetch('results.json');if(!r.ok)throw Error('数据读取失败');data=await r.json();$('summary').innerHTML=table(['方法','来源数',...cols.map(c=>c[1]),'FID512↓','Diversity300'],data.summary.map(s=>[labels[s.arm],512,...cols.map(([k,_,f])=>num(s.metrics[k].mean==null?null:s.metrics[k].mean*f)),num(s.FID_512),num(s.Diversity_300)]));$('scope').textContent='GT接触帧足速有效来源：'+data.summary.map(s=>labels[s.arm]+' '+s.metrics.GT_contact_horizontal_speed_proxy_m_s.valid_sources+'/512').join('；')+'。原生CLIP截断 '+data.CLIP_truncated_sources+'/512。GT的Matching／R@k是同候选组参考，不是人工正确率或数学上限。';const shown=cols.filter(c=>Object.values(data.effects)[0][c[0]]);$('effects').innerHTML=table(['差值方向',...shown.map(c=>c[1]+' Δ [95%CI]')],Object.entries(data.effects).map(([name,v])=>[esc(name),...shown.map(([k,_,f])=>num(v[k].mean_difference*f)+' ['+v[k].source_bootstrap95CI.map(x=>num(x*f)).join(', ')+']')]));$('legend').innerHTML=Object.entries(labels).map(([a,l])=>'<span style="color:'+colors[a]+'">● '+l+'</span>').join('');$('variance').textContent='GT前两主成分解释方差：'+data.PCA.explained_variance.map(v=>num(v*100,2)+'%').join('、')+'；其余维度未显示。';plots();draw();document.body.dataset.ready='true';}
$('search').oninput=draw;$('reset').onclick=()=>{$('search').value='';draw();};$('y').onchange=plots;main().catch(e=>{console.error(e);$('scope').textContent='加载失败：'+e.message;});
</script></html>'''


if __name__ == '__main__':
    main()
