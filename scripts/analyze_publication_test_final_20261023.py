#!/usr/bin/env python3
"""Append-only final 512-source report; inherit completed motion audits, no model calls."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np

from itm.models.mdm_correction import ROOT, artifact, read, verify
from run_expanded_canonical_training import write
from publication_head_fid_verification import covariance_support_fid
from publication_multimodality_metrics import bootstrap_means
from analyze_publication_test_stage3_full_20261022 import HTML as PRIOR_HTML, KEYS, summarize_populations

BASE = ROOT/'outputs/itm_rework/analysis/publication-test-main-20261021-v1'
PRIOR = ROOT/'outputs/itm_rework/analysis/publication-test-main-stage3-results-20261022-v1'
OUT = ROOT/'outputs/itm_rework/analysis/publication-test-main-final-results-20261023-v1'
PLAN = ROOT/'docs/itm_rework/protocol/publication_test_main_20261021_v1/plan.json'
SEEDS = [20261012, 20261013, 20261014]
SAMPLES = [20261112, 20261113, 20261114]


def population_metrics(plan, records, ids):
    previous_receipt = read(PRIOR/'completion_delivery.json')
    previous_audit = read(verify(previous_receipt['numeric']))
    assert previous_receipt['status'] == previous_audit['status'] == 'passed'
    old = {(r['arm'], r['training_seed'], r['sampling_seed']): r
           for r in previous_audit['independent_FID']}
    with np.load(verify(plan['semantic_reference'])) as z:
        assert z['ids'].tolist() == ids
        gt = z['gt'].astype(float)
    cached = read(BASE/'population_metrics.json')['populations']
    assert len(records) == len(cached) == 21
    rng = np.random.RandomState(20261213)
    a, b = [rng.choice(512, 300, replace=False) for _ in range(2)]
    populations, checks = [], []
    for pid, refs in sorted(records.items()):
        assert len(refs) == 16
        arm, seed, sample = pid.split('-')
        seed, sample = int(seed) or None, int(sample)
        by_id = {}
        for ref in refs:
            with np.load(verify(ref)) as z:
                for mid, value in zip(z['ids'].tolist(), z['motion']):
                    assert mid not in by_id
                    by_id[mid] = value.astype(float)
        assert set(by_id) == set(ids)
        motion = np.array([by_id[mid] for mid in ids])
        value = cached[pid]
        if sample in SAMPLES[:2]:
            check = dict(old[arm, seed, sample],
                         inherited_from_two_draw_report=artifact(PRIOR/'completion_delivery.json'))
        else:
            fid, support = covariance_support_fid(gt, motion)
            check = dict(arm=arm, training_seed=seed, sampling_seed=sample,
                         independent_FID=fid, **support)
        np.testing.assert_allclose(check['independent_FID'], value['FID_512'], atol=1e-7, rtol=0)
        div = float(np.linalg.norm(motion[a]-motion[b], axis=-1).mean())
        np.testing.assert_allclose(div, value['Diversity_300'], atol=2e-6, rtol=0)
        populations.append(dict(arm=arm, training_seed=seed, sampling_seed=sample,
                                sources=512, **{k: value[k] for k in ['FID_512', 'Diversity_300']}))
        checks.append(check)
    return populations, checks


def final_html():
    html = PRIOR_HTML
    replacements = [
        ('完整512来源 · 三训练种子与两次采样', '完整512来源 · 三训练种子与三次采样'),
        ('完整512来源 · 三训练种子 × 两次采样', '完整512来源 · 三训练种子 × 三次采样'),
        ('阶段3及两段恢复的全部输出已通过完整数值与动作浏览器检查。相同512个独立来源、三控制训练种子、两次采样，共7168条生成输出全部保留，GT另列512条参考。第三次采样尚未补齐；人工语义待审、正式test尚未认证。',
         '四个阶段全部完成，10752条生成输出、333312项动作质量重算及4608个四方动作视图通过。相同512个独立来源、三控制训练种子、三次采样，GT另列512条参考。人工语义待审、正式test尚未认证。'),
        ('实时恢复进度与动作', '完整512来源动作'),
        ('/analysis-assets/publication-test-main-stage2-results-20261022-v1/index.html',
         '/analysis-assets/publication-test-main-stage3-results-20261022-v1/index.html'),
        ('首次采样完整512来源及FID', '已归档的两次采样结果'),
        ('两次采样', '三次采样'), ('十四个', '二十一个'),
        ('7680', '11264'),
        ('<option>20261113</option></select>', '<option>20261113</option><option>20261114</option></select>'),
        ('不覆盖未来种子或末次采样的不确定性', '不覆盖未来训练种子或更多采样重复的不确定性'),
    ]
    for old, new in replacements:
        assert old in html, old
        html = html.replace(old, new)
    return html


def main():
    if OUT.exists():
        raise FileExistsError('Fresh report identity required')
    plan = read(PLAN)
    complete = read(BASE/'completion_delivery.json')
    numeric = read(verify(complete['numeric']))
    native_effects = read(verify(complete['paired_source_effects']))['effects']
    assert complete['status'] == numeric['status'] == 'passed'
    assert numeric['rows'] == 10752 and numeric['populations'] == 21
    assert numeric['scalar_replays'] == 333312
    assert not complete['formal_test_admitted']
    evidence = [artifact(BASE/'completion_delivery.json')]
    for stage in [1, 2, 3, 4]:
        d = read(BASE/f'stage{stage}_delivery.json')
        assert d['status'] == 'passed'
        for key in ['numeric', 'browser']:
            assert read(verify(d[key]))['status'] == 'passed'
        evidence.append(artifact(BASE/f'stage{stage}_delivery.json'))
    examples = {r['motion_id']: r for r in plan['examples']}
    ids = list(examples)
    assert len(ids) == len({r['source_group_id'] for r in examples.values()}) == 512
    rows, archives = [], []
    seen, noise, clip = set(), {}, {}
    by_source = defaultdict(lambda: defaultdict(list))
    embeddings = defaultdict(list)
    for job in plan['jobs']:
        index = read(BASE/'rows'/(job['id']+'.json'))
        for key in ['id', 'arm', 'checkpoint', 'training_seed', 'sampling_seed', 'indices', 'group']:
            assert index[key] == job[key]
        assert len(index['rows']) == 32
        verify(index['archive'])  # Full compressed provenance retained, not duplicated/decompressed again.
        archives.append(index['archive'])
        embeddings[job['population']].append(index['embeddings'])
        for r in index['rows']:
            mid, arm, seed, sample = (r[k] for k in ['motion_id', 'arm', 'training_seed', 'sampling_seed'])
            key = (arm, seed, sample, mid)
            assert key not in seen
            seen.add(key)
            assert r['input'] == examples[mid]['input'] and r['checkpoint'] == job['checkpoint']
            assert not r['formal_test_admitted']
            nk = (mid, sample)
            if nk in noise:
                assert noise[nk] == r['random_plan_id']
            if mid in clip:
                assert clip[mid] == r['text_embedding_sha256']
            noise[nk], clip[mid] = r['random_plan_id'], r['text_embedding_sha256']
            row = dict(arm=arm, training_seed=seed, sampling_seed=sample,
                       motion_id=mid, caption=examples[mid]['caption'], metrics=r['metrics'])
            rows.append(row)
            by_source[mid][arm].append(row)
    assert len(rows) == 10752 and len(noise) == 1536
    for arms in by_source.values():
        assert len(arms['MDM']) == 3
        for arm in ['absolute', 'controlnet']:
            assert len(arms[arm]) == 9
            assert {(r['training_seed'], r['sampling_seed']) for r in arms[arm]} == {
                (s, d) for s in SEEDS for d in SAMPLES}
    previous = read(verify(read(verify(read(PRIOR/'completion_delivery.json')['numeric']))['results']))
    rows += [r for r in previous['rows'] if r['arm'] == 'GT']
    assert len(rows) == 11264
    summary = []
    for arm in ['GT', 'MDM', 'absolute', 'controlnet']:
        group = [r for r in rows if r['arm'] == arm]
        seeds = SEEDS if arm in ['absolute', 'controlnet'] else [None]
        metrics = {}
        for key in KEYS:
            values = [np.mean([r['metrics'][key] for r in group if r['training_seed'] == seed]) for seed in seeds]
            metrics[key] = dict(mean=float(np.mean(values)),
                                training_seed_std=float(np.std(values, ddof=1)) if len(values)>1 else None)
        summary.append(dict(arm=arm, sources=512, outputs=len(group), metrics=metrics))
    effects = {}
    for one, two in [('absolute', 'MDM'), ('controlnet', 'MDM'), ('controlnet', 'absolute')]:
        name = one+'-minus-'+two
        effects[name] = {}
        for key in KEYS:
            delta = [float(np.mean([r['metrics'][key] for r in by_source[mid][one]])-
                           np.mean([r['metrics'][key] for r in by_source[mid][two]])) for mid in ids]
            value = dict(mean_difference=float(np.mean(delta)),
                         source_bootstrap95CI=bootstrap_means(delta, seed=20261021), sources=512)
            original = native_effects[name][key]
            np.testing.assert_allclose(value['mean_difference'], original['mean_difference'], atol=1e-12, rtol=0)
            np.testing.assert_allclose(value['source_bootstrap95CI'], original['source_bootstrap95CI'], atol=1e-12, rtol=0)
            effects[name][key] = value
    populations, checks = population_metrics(plan, embeddings, ids)
    OUT.mkdir()
    write(OUT/'results.json', dict(status='completed_three_training_seeds_three_sampling_draws_provisional',
        sources=512, source_ids=ids, outputs=10752, rows=rows, summary=summary, effects=effects,
        training_seeds=SEEDS, sampling_seeds=SAMPLES, source_bootstrap_resamples=2000,
        source_bootstrap_seed=20261021, scientific_plan=artifact(PLAN), evidence=evidence,
        archives=archives, populations=populations, FID_summary=summarize_populations(populations),
        FID_reason='21 separate complete512-source populations, draws averaged per trained seed; no pooled FID.',
        formal_test_admitted=False, annotation_review='pending', model_calls=0, training_updates=0))
    (OUT/'index.html').write_text(final_html(), encoding='utf-8')
    write(OUT/'audit.json', dict(status='passed', results=artifact(OUT/'results.json'),
        page=artifact(OUT/'index.html'), generator=artifact(Path(__file__)),
        inherited_report_code=artifact(ROOT/'scripts/analyze_publication_test_stage3_full_20261022.py'),
        scientific_evidence=evidence, sources=512, outputs=10752, displayed_rows=11264,
        jobs=336, paired_noise_groups=1536, CLIP_hashes_equal=True,
        inherited_motion_quality_scalar_replays=333312, native_source_effects_reproduced=True,
        independent_FID=checks, pooled_FID_computed=False, source_selection_by_quality=False,
        model_calls=0, formal_test_admitted=False))
    print(json.dumps(dict(status='passed', sources=512, outputs=10752, populations=21,
                         FID_summary=summarize_populations(populations))), flush=True)


if __name__ == '__main__':
    main()
