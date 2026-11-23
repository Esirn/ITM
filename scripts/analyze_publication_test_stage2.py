#!/usr/bin/env python3
"""Completed three-trained-seed / first-draw test comparison; no model calls."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from itm.models.mdm_correction import ROOT, artifact, read, verify
from publication_head_full_metrics import retrieval_scores
from publication_head_fid_verification import covariance_support_fid
from publication_multimodality_metrics import bootstrap_means
from run_expanded_canonical_training import write
from analyze_publication_test_stage1 import HTML, EFFECT_KEYS

BASE = ROOT / 'outputs/itm_rework/analysis/publication-test-main-20261021-v1'
FIRST = ROOT / 'outputs/itm_rework/analysis/publication-test-main-stage1-results-20261021-v1'
OUT = ROOT / 'outputs/itm_rework/analysis/publication-test-main-stage2-results-20261022-v1'
PLAN = ROOT / 'docs/itm_rework/protocol/publication_test_main_20261021_v1/plan.json'
SEEDS = [20261012, 20261013, 20261014]
ARMS = ['GT', 'MDM', 'absolute', 'controlnet']


def presentation():
    html = HTML
    def replace(old, new, count=1):
        nonlocal html
        assert html.count(old) == count, old
        html = html.replace(old, new)
    replace('512来源 · 阶段1共同结果', '512来源 · 三训练种子首次采样')
    replace('512来源 · 首训练种子与首采样共同结果', '512来源 · 三训练种子 × 首次采样')
    replace('同一512个独立来源，训练20261012／采样20261112。三方法共1536条输出全部保留；GT另列参考。当前为阶段1初步结果，完整三训练种子×三采样仍在推进，人工文本／动作一致性待审，正式test尚未认证。论文与模型保持当前版本。',
            '同一512个独立来源，控制模型训练20261012／20261013／20261014，采样20261112。MDM仅生成512条，两个控制模型各1536条，共3584条全部保留；GT另列512条参考。三训练种子×三采样尚未完成，人工语义待审，正式test尚未认证。论文与模型保持当前版本。')
    replace('每方法相同512来源；FID用完整512条嵌入计算。',
            '每方法相同512来源。控制模型先按训练种子分别计算，再列种子均值±样本SD；MDM只有一次采样，不复制成三个训练种子。FID在每个完整512来源群体内计算，再对三个FID取均值±SD，不将1536条当成1536个独立来源。')
    replace('<div class="scroll" id="summary"></div>', '<div class="scroll" id="summary"></div><h3>完整512来源的各个群体</h3><div class="scroll" id="populations"></div>')
    replace('先在同来源相减，再对512来源做2000次bootstrap（种子20261021）；区间只反映当前一个训练种子／一次采样的来源变异，未包含训练与采样重复的不确定性。',
            '先对每来源的三个控制模型训练种子取均值，再与同来源MDM或另一模型相减，对512来源做2000次bootstrap（种子20261021）。区间以现有三个权重为条件，只反映来源变异，不覆盖未来训练种子或其他采样的变异；训练种子SD在共同表另列。')
    replace('<label>纵轴 <select id="y">', '<label>训练种子 <select id="seed"><option>20261012</option><option>20261013</option><option>20261014</option></select></label><label>纵轴 <select id="y">')
    replace('每个点对应一个来源的一次输出。', '图中GT与MDM共用同一份，每个控制模型显示所选训练种子的512条输出；每图2048点。切换种子不改变上面的三种子汇总。')
    replace('仅用512条GT拟合PCA，再投影全部三方法；', '仅用512条GT拟合PCA，再投影三方法；图中控制模型按所选训练种子显示，')
    replace('嵌入下方的原动作页固定到当前来源、训练20261012／采样20261112；可直接播放。',
            '下方原动作页固定到所选来源、训练种子／采样20261112；可直接播放。切换种子后请重新点击来源播放。')
    replace('function plots(){', "function visibleRows(){return data.per_source.filter(r=>r.arm==='GT'||r.arm==='MDM'||r.training_seed===Number($('seed').value));}\nfunction plots(){")
    replace('data.per_source.map(row=>', 'visibleRows().map(row=>', 2)
    replace('rows=data.per_source.filter(r=>', 'rows=visibleRows().filter(r=>')
    replace('2048行（512来源×GT及三方法）', '2048行（当前种子，512来源×GT及三方法；完整数据4096行）')
    replace("mid+' · 训练20261012／采样20261112 '", "mid+' · 训练'+$('seed').value+'／采样20261112 '")
    replace("[['seed','20261012'],['sampling','20261112'],['case',mid]]", "[['seed',$('seed').value],['sampling','20261112'],['case',mid]]")
    replace("...cols.map(([k,_,f])=>num(s.metrics[k].mean==null?null:s.metrics[k].mean*f)),num(s.FID_512),num(s.Diversity_300)",
            "...cols.map(([k,_,f])=>num(s.metrics[k].mean==null?null:s.metrics[k].mean*f)+(s.metrics[k].training_seed_std==null?'':' ± '+num(s.metrics[k].training_seed_std*f))),num(s.FID_512)+(s.FID_training_seed_std==null?'':' ± '+num(s.FID_training_seed_std)),num(s.Diversity_300)+(s.Diversity_training_seed_std==null?'':' ± '+num(s.Diversity_training_seed_std))")
    replace("$('scope').textContent='GT接触帧足速有效来源：'", "$('populations').innerHTML=table(['方法／训练种子','来源数',...cols.map(c=>c[1]),'FID512↓','Diversity300'],data.populations.map(s=>[labels[s.arm]+' / '+(s.training_seed??'共用'),512,...cols.map(([k,_,f])=>num(s.metrics[k].mean==null?null:s.metrics[k].mean*f)),num(s.FID_512),num(s.Diversity_300)]));$('scope').textContent='GT接触帧足速有效来源：'")
    replace("$('search').oninput=draw;", "$('seed').onchange=()=>{plots();draw();$('motion-wrap').hidden=true;$('selected').textContent='训练种子已切换，请点击来源播放对应动作。';};$('search').oninput=draw;")
    return html


def main():
    if OUT.exists():
        raise FileExistsError('Fresh append-only presentation identity required')
    plan = read(PLAN)
    assert artifact(PLAN)['sha256'] == '742ccbd5cff6ae6821af64bddcd6c287f2f10b6913685d184ff876f8d1a603ff'
    deliveries = [read(BASE / f'stage{s}_delivery.json') for s in [1, 2]]
    queues = [ROOT / f'outputs/itm_rework/method/publication_test_main_authorized_20261021_v1/stage{s}/queue_status.json' for s in [1, 2]]
    for s, delivery in enumerate(deliveries, 1):
        assert delivery['status'] == 'passed' and not delivery['formal_test_admitted']
        for key in ['numeric', 'browser']:
            assert read(verify(delivery[key]))['status'] == 'passed'
        assert read(queues[s-1])['status'] == 'completed'
    first_delivery = read(FIRST / 'completion_delivery.json')
    assert first_delivery['status'] == 'passed'
    first_audit = read(verify(first_delivery['numeric']))
    first = read(verify(first_audit['results']))
    examples = {r['motion_id']: r for r in plan['examples']}
    ids = list(examples)
    with np.load(verify(plan['semantic_reference'])) as z:
        assert z['ids'].tolist() == ids
        gt, gt_text = z['gt'].astype(float), z['text'].astype(float)
    table, embedding, noise, clip, inputs = {}, defaultdict(dict), {}, {}, []
    selected = [j for j in plan['jobs'] if j['stage'] in [1, 2]]
    for stage in [1, 2]:
        assert set(read(queues[stage-1])['completed_jobs']) == {j['id'] for j in selected if j['stage'] == stage}
    replay = 0
    for job in selected:
        path = BASE / 'rows' / (job['id'] + '.json')
        p = read(path)
        for key in ['id', 'arm', 'training_seed', 'sampling_seed', 'indices', 'population', 'stage']:
            assert p[key] == job[key]
        verify(p['archive'])
        with np.load(verify(p['embeddings'])) as z:
            mids, text, emb = z['ids'].tolist(), z['text'], z['motion']
        assert mids == [ids[i] for i in job['indices']]
        np.testing.assert_allclose(text, gt_text[job['indices']], atol=2e-5, rtol=0)
        if job['stage'] == 2:
            matching, ranks = retrieval_scores(text, emb, [dict(candidates=list(range(32)), query_count=32)])
        for i, row in enumerate(p['rows']):
            mid, arm, seed = row['motion_id'], row['arm'], row['training_seed']
            assert mid == mids[i] and row['input'] == examples[mid]['input']
            assert row['sampling_seed'] == 20261112 and not row['formal_test_admitted']
            if job['stage'] == 2:
                np.testing.assert_allclose(row['metrics']['matching_score'], matching[i], atol=1e-10, rtol=1e-10)
                assert row['metrics']['retrieval_rank_32candidate'] == ranks[i]
                for k in [1, 2, 3]:
                    assert row['metrics'][f'R_precision_top{k}_32candidate'] == float(ranks[i] <= k)
                replay += 5
            if mid in noise:
                assert noise[mid] == row['random_plan_id'] and clip[mid] == row['text_embedding_sha256']
            noise[mid], clip[mid] = row['random_plan_id'], row['text_embedding_sha256']
            assert (arm, seed, mid) not in table
            table[arm, seed, mid] = row['metrics']
            embedding[arm, seed][mid] = emb[i].astype(float)
        inputs.append(dict(rows=artifact(path), archive=p['archive'], embeddings=p['embeddings']))
    assert len(selected) == 112 and len(table) == 3584 and len(noise) == 512
    for r in first['per_source']:
        if r['arm'] == 'GT':
            table['GT', None, r['motion_id']] = r['metrics']
        else:
            assert table[r['arm'], None if r['arm'] == 'MDM' else SEEDS[0], r['motion_id']] == r['metrics']
    groups = [('GT', None), ('MDM', None)] + [(arm, seed) for arm in ARMS[2:] for seed in SEEDS]
    arrays = {g: gt if g[0] == 'GT' else np.array([embedding[g][mid] for mid in ids]) for g in groups}
    cached = read(BASE / 'population_metrics.json')['populations']
    prior_fid = {c['arm']: c for c in first_audit['independent_FID']}
    rng = np.random.RandomState(20261213)
    a, b = [rng.choice(512, 300, replace=False) for _ in range(2)]
    populations, fid_checks = [], []
    for arm, seed in groups:
        metrics = {}
        for key in table[arm, seed, ids[0]]:
            values = [table[arm, seed, mid][key] for mid in ids if table[arm, seed, mid][key] is not None]
            metrics[key] = dict(mean=float(np.mean(values)) if values else None, valid_sources=len(values))
        div = float(np.linalg.norm(arrays[arm, seed][a]-arrays[arm, seed][b], axis=-1).mean())
        if arm == 'GT':
            fid = 0.
        else:
            pid = f'{arm}-{seed or 0}-20261112'
            fid = cached[pid]['FID_512']
            if seed in [None, SEEDS[0]]:
                check = dict(prior_fid[arm], training_seed=seed, inherited=True)
                np.testing.assert_allclose(check['independent_FID'], fid, atol=1e-7, rtol=0)
            else:
                independent, support = covariance_support_fid(gt, arrays[arm, seed])
                np.testing.assert_allclose(independent, fid, atol=1e-7, rtol=0)
                check = dict(arm=arm, training_seed=seed, independent_FID=independent, inherited=False, **support)
            np.testing.assert_allclose(div, cached[pid]['Diversity_300'], atol=2e-6, rtol=0)
            fid_checks.append(check)
        populations.append(dict(arm=arm, training_seed=seed, sampling_seed=20261112, sources=512,
                                metrics=metrics, FID_512=fid, Diversity_300=div))
    summary = []
    for arm in ARMS:
        rows = [p for p in populations if p['arm'] == arm]
        metrics = {}
        for key in rows[0]['metrics']:
            values = [p['metrics'][key]['mean'] for p in rows if p['metrics'][key]['mean'] is not None]
            metrics[key] = dict(mean=float(np.mean(values)) if values else None,
                training_seed_std=float(np.std(values, ddof=1)) if len(values)>1 else None,
                valid_sources=rows[0]['metrics'][key]['valid_sources'])
        summary.append(dict(arm=arm, sources=512, outputs=512*len(rows), trained_seeds=0 if arm in ['GT','MDM'] else 3,
            metrics=metrics, FID_512=float(np.mean([p['FID_512'] for p in rows])),
            FID_training_seed_std=float(np.std([p['FID_512'] for p in rows], ddof=1)) if len(rows)>1 else None,
            Diversity_300=float(np.mean([p['Diversity_300'] for p in rows])),
            Diversity_training_seed_std=float(np.std([p['Diversity_300'] for p in rows], ddof=1)) if len(rows)>1 else None))
    source_means = {}
    for arm in ARMS:
        seeds = [None] if arm in ['GT', 'MDM'] else SEEDS
        for mid in ids:
            source_means[arm, mid] = {key: float(np.mean([table[arm, seed, mid][key] for seed in seeds])) for key in EFFECT_KEYS}
    effects = {}
    for one, two in [('absolute', 'MDM'), ('controlnet', 'MDM'), ('controlnet', 'absolute')]:
        effects[one+'-minus-'+two] = {}
        for key in EFFECT_KEYS:
            delta = [source_means[one, mid][key]-source_means[two, mid][key] for mid in ids]
            effects[one+'-minus-'+two][key] = dict(mean_difference=float(np.mean(delta)),
                source_bootstrap95CI=bootstrap_means(delta, seed=20261021), sources=512)
    values, vectors = np.linalg.eigh(np.cov(gt, rowvar=False))
    basis = vectors[:, -2:][:, ::-1].copy()
    for c in range(2):
        basis[:, c] *= 1 if basis[np.abs(basis[:, c]).argmax(), c] >= 0 else -1
    projected = {g: (arr-gt.mean(0)) @ basis for g, arr in arrays.items()}
    rows = [dict(arm=arm, training_seed=seed, sampling_seed=20261112, motion_id=mid,
        caption=examples[mid]['caption'], source_group_id=examples[mid]['source_group_id'],
        CLIP_truncated=examples[mid]['CLIP_truncated'], metrics=table[arm, seed, mid],
        embedding2d=projected[arm, seed][i].tolist()) for arm, seed in groups for i, mid in enumerate(ids)]
    assert len(rows) == 4096
    # Same GT fit reproduces the old first-stage projection, with no camera refit
    # for whichever trained seed the user happens to view.
    lookup = {(r['arm'], r['training_seed'], r['motion_id']): r for r in rows}
    for r in first['per_source']:
        seed = None if r['arm'] in ['GT', 'MDM'] else SEEDS[0]
        np.testing.assert_allclose(r['embedding2d'], lookup[r['arm'], seed, r['motion_id']]['embedding2d'], atol=1e-12, rtol=0)
    html = presentation()
    OUT.mkdir()
    data = dict(status='three_trained_seeds_first_draw_provisional', sources=512, outputs=3584, training_seeds=SEEDS,
        sampling_seed=20261112, source_ids=ids, summary=summary, populations=populations, effects=effects,
        source_bootstrap_resamples=2000, source_bootstrap_seed=20261021, per_source=rows,
        PCA=dict(fit='GT only, same projection as stage1', explained_variance=(values[-2:][::-1]/values.sum()).tolist()),
        CLIP_truncated_sources=first['CLIP_truncated_sources'], plan=artifact(PLAN), input_artifacts=inputs,
        formal_test_admitted=False, annotation_review='pending', model_calls=0, training_updates=0)
    write(OUT/'results.json', data)
    (OUT/'index.html').write_text(html, encoding='utf-8')
    write(OUT/'audit.json',dict(status='passed',results=artifact(OUT/'results.json'),page=artifact(OUT/'index.html'),
        generator=artifact(Path(__file__)),template=artifact(ROOT/'scripts/analyze_publication_test_stage1.py'),plan=artifact(PLAN),
        stage_deliveries=[artifact(BASE/f'stage{s}_delivery.json') for s in [1,2]],first_report=artifact(FIRST/'completion_delivery.json'),
        sources=512,outputs=3584,populations=7,displayed_rows=4096,paired_noise_groups=512,CLIP_hashes_equal=True,
        inherited_kinetic_scalar_replays=sum(read(verify(d['numeric']))['scalar_replays'] for d in deliveries),
        inherited_retrieval_scalar_replays=first_audit['new_retrieval_scalar_replays'],new_retrieval_scalar_replays=replay,
        independent_FID=fid_checks,PCA_stage1_parity_rows=2048,formal_test_admitted=False,model_calls=0))
    print(json.dumps(dict(status='passed',sources=512,outputs=3584,rows=len(rows),new_retrieval_replays=replay,
                         FID=[(r['arm'],r['FID_512'],r['FID_training_seed_std']) for r in summary]),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
