#!/usr/bin/env python3
"""Frozen32 text+head conditions, ten addressed draws, four MDM architectures."""
import argparse
import csv
import fcntl
import hashlib
import itertools
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
from itm.models.mdm_correction import ROOT, artifact, verify, read, array_sha, encode_control
from itm.models.mdm_imu_control import make_text_imu_guidance_model
from itm.models.mdm_sampling import sample_addressed_ddpm
from itm.models.mdm_controlnet_baseline import convert_loaded_model
from itm.metrics.canonical_b0 import evaluate_motion
from itm.metrics.sensor_relative import evaluate_sensor_relative
from run_expanded_canonical_training import write
from run_mdm_correction_worker import batch_inputs
from mdm_ric_only_runtime import load_ric_model
from run_publication_injection_full_v2 import FullGuard, co_embeddings
from evaluate_head_semantics import load_evaluator
from analyze_head_condition_contribution import quality_proxy
from itm_contended_gpu_preflight import preflight_gpu
from publication_multimodality_metrics import condition_metrics, joint_variation, bootstrap_means, PAIRS

IDENTITY = 'publication_multimodality_20261019_v1'
PROTOCOL = ROOT/'docs/itm_rework/protocol'/IDENTITY
ANALYSIS = ROOT/'outputs/itm_rework/analysis/publication-multimodality-20261019-v1'
RUN = ROOT/'outputs/itm_rework/method/publication_multimodality_authorized_20261019_v1'
SEEDS = (20261012, 20261013, 20261014)
SAMPLES = tuple(range(20261112, 20261122))
ARMS = ('MDM', 'absolute', 'controlnet', 'frozen_copy')
HISTORY = {
    'absolute': ('publication_head_full_20261014_v1', 'publication_head_full_authorized_20261014_v1', 'publication-head-full-20261014-v1'),
    'controlnet': ('publication_controlnet_full_20261016_v1', 'publication_controlnet_full_authorized_20261016_v1', 'publication-controlnet-full-20261016-v1'),
    'frozen_copy': ('publication_frozen_copy_full_20261016_v1', 'publication_frozen_copy_full_authorized_20261016_v1', 'publication-frozen-copy-full-20261016-v1')}
OFFICIAL_METRICS = Path('/home/a200/0relatedworks/motion-diffusion-model/data_loaders/humanml/utils/metrics.py')


def jid(arm, seed, sample): return f'{arm}-{seed or 0}-{sample}'


def prepare():
    if PROTOCOL.exists() or ANALYSIS.exists() or RUN.exists(): raise FileExistsError('Fresh experiment identity required')
    original = read(ROOT/'docs/itm_rework/protocol'/HISTORY['absolute'][0]/'plan.json')
    ranked = sorted(original['examples'], key=lambda r: hashlib.sha256(('publication-mm32-20261019:'+r['source_group_id']).encode()).hexdigest())
    examples = sorted(ranked[:32], key=lambda r: r['motion_id'])
    selected = {r['motion_id'] for r in examples}
    dataset = read(verify(original['dataset']))
    assert len(selected) == 32 and len({r['source_group_id'] for r in examples}) == 32
    assert all(r['split'] == 'val' for r in dataset['records'] if r['motion_id'] in selected)
    assert not {r['source_group_id'] for r in examples} & {r['source_group_id'] for r in dataset['records'] if r['split'] == 'train'}
    rng = np.random.RandomState(20261019)
    official_pairs = list(zip(rng.choice(10, 9, replace=False).tolist(), rng.choice(10, 9, replace=False).tolist()))
    models, old_passes, dependencies = [], [], []
    for history in HISTORY.values():
        path = ROOT/'docs/itm_rework/protocol'/history[0]/'plan.json'
        old = read(path); delivery = ROOT/'outputs/itm_rework/analysis'/history[2]/'completion_delivery.json'
        assert read(delivery)['status'] == 'passed'
        assert old['common'] == original['common'] and old['dataset'] == original['dataset']
        dependencies += [artifact(path), artifact(delivery)]
        for job in old['jobs']:
            if job['arm'] not in ARMS: continue
            modelkey = (job['arm'], job['training_seed'])
            if not any((m['arm'], m['training_seed']) == modelkey for m in models):
                models.append(dict(arm=job['arm'], training_seed=job['training_seed'], checkpoint=job['checkpoint']))
            passed = artifact(ROOT/'outputs/itm_rework/method'/history[1]/job['id']/'artifacts/pass.json')
            old_passes.append(dict(job=job, result=passed))
    assert len(models) == 10 and len(old_passes) == 30
    dependencies += original['semantic_assets'].values()
    dependencies += [artifact(ROOT/'scripts'/name) for name in [
        'run_publication_multimodality.py', 'publication_multimodality_metrics.py', 'mdm_ric_only_runtime.py',
        'run_publication_injection_full_v2.py', 'run_mdm_correction_worker.py', 'analyze_head_condition_contribution.py',
        'check_publication_multimodality_frontend.cjs']]
    dependencies += [artifact(ROOT/path) for path in [
        'src/itm/models/mdm_controlnet_baseline.py', 'src/itm/models/mdm_sampling.py',
        'src/itm/demo/static/multimodality-review.html', 'src/itm/demo/static/multimodality-review.js',
        'src/itm/demo/static/review-geometry.js', 'tests/test_publication_multimodality.py',
        'outputs/itm_rework/protocol/publication_injection_ric_runtime_20261019_v2/receipt.json',
        'outputs/itm_rework/vendor/motionlab_20261017_v1/rfmotion/data/humanml/utils/metrics.py']]
    dependencies += [artifact(OFFICIAL_METRICS), artifact(ROOT/'docs/itm_rework/protocol/ACTIVE_HEAD_METHOD_20261015.json')]
    for a in dependencies: verify(a)
    PROTOCOL.mkdir(parents=True); ANALYSIS.mkdir(parents=True)
    for r in examples:
        write(ANALYSIS/'GT'/(r['motion_id']+'.json'), read(Path(original['analysis_directory'])/'GT'/(r['motion_id']+'.json')))
    reused = []
    for entry in old_passes:
        passed = read(verify(entry['result'])); rows = []
        assert passed['checkpoint'] == entry['job']['checkpoint']
        with np.load(verify(passed['embeddings'])) as z:
            ids = z['ids'].tolist()
            for historical in passed['rows']:
                mid = historical['motion_id']
                if mid not in selected: continue
                index = ids.index(mid); verify(historical['source'])
                row = dict(historical, embedding=z['generated'][index].tolist(), text_embedding=z['text'][index].tolist(), reused=True,
                           historical_result=entry['result'])
                with np.load(verify(row['source'])) as value: motion = value['motion'][0]
                write(ANALYSIS/'cases'/passed['id']/(mid+'.json'), dict(motion=motion.tolist(), **row))
                rows.append(row)
        assert [r['motion_id'] for r in rows] == [r['motion_id'] for r in examples]
        write(ANALYSIS/'passes'/(passed['id']+'.json'), dict(**entry['job'], rows=rows, reused=True))
        reused.append(dict(id=passed['id'], result=entry['result'], samples=32))
    models.sort(key=lambda m: (ARMS.index(m['arm']), m['training_seed'] or 0))
    jobs = [dict(**model, sampling_seed=sample, id=jid(model['arm'], model['training_seed'], sample))
            for model in models for sample in SAMPLES[3:]]
    probe_jobs = [dict(**m, sampling_seed=SAMPLES[0], id=jid(m['arm'], m['training_seed'], SAMPLES[0])) for m in models]
    plan = dict(version=IDENTITY, dataset=original['dataset'], common=original['common'], semantic_assets=original['semantic_assets'],
        mdm_root=original['mdm_root'], examples=examples, models=models, jobs=jobs, probe_jobs=probe_jobs,
        training_seeds=list(SEEDS), sampling_seeds=list(SAMPLES), sampling=original['sampling'],
        source_selection=dict(method='lowest32 sha256(publication-mm32-20261019:+source_group_id) among157 frozen val sources; then motion_id order',
                              generation_metrics_used=False, fixed_review_sources_forced=False, full_pool=157),
        reused_passes=reused, distinct_pairs=PAIRS, official_9pairs=official_pairs,
        official_metric_source=artifact(OFFICIAL_METRICS), official_pair_seed=20261019,
        official_pair_note='Same two independent no-replacement index draws as the local official calculate_multimodality; self pairs retained and disclosed. All45 distinct pairs are primary.',
        analysis_directory=str(ANALYSIS), preferred_gpu_uuid='GPU-43c2f925-db05-c655-bb46-25196d0627d6',
        expected_artifacts=dependencies, budget=dict(samples=2240, reused_samples=960, comparison_samples=3200, samples_per_job=32,
            jobs=70, mdm_calls=2240000, branch_examples=8960000, training_updates=0, absolute_seconds=28800,
            per_job_seconds=900, probe_seconds=600, probe_samples=10, memory_bytes=8*1024**3, first_failure_stop=True, automatic_failure_retry=False),
        scientific_limits=['Fixed32 development val conditions, no formaltest or subject/pretraining-disjoint claim.',
            'Ten samples within each frozen text+head condition; MDM fixes text+length, with no IMU condition. No best-of selection.',
            '3 trained seeds per IMU architecture, one frozen text-only backbone; sample repeats are not training seeds.',
            'Primary conditionalMM is the mean of45 distinct full-body evaluator embedding distances per condition; fixed official-style9 pairs also reported.',
            'Diversity across different conditions and FID cannot answer within-condition variation; no32-source FID or cropped standardFID.',
            'More variation is not automatically better. Report head error across10 draws, repeat SD, root/head/unobserved joint spread, Matching, jerk and floor/contact proxies.',
            'Unobserved21-joint spread is a root-relative kinematic diagnostic, not a semantic-success score or cropped standard evaluator.',
            '3 existing sample seeds reused exactly,7 new seeds per model;10-model validation probe replays historical noise and is not an independent performance trial.',
            'Source summaries average training seeds within source before source bootstrap. No confidence intervals treating3200 outputs as independent sources.',
            'Candidate frozen-copy not automatically adopted; no model, guidance or training change. Human semantic reviews remain pending.'])
    write(PROTOCOL/'plan.json', plan)
    write(ANALYSIS/'live.json', dict(title='步骤17 · 固定条件多样性32×10', status='prepared', plan=artifact(PROTOCOL/'plan.json'),
        examples=examples, models=models, training_seeds=list(SEEDS), sampling_seeds=list(SAMPLES),
        completed_samples=0, total_samples=2240, reused_samples=960, comparison_samples=3200, passes=len(reused),
        notes=plan['scientific_limits'], summary={}, progress=None))
    summarize(plan, final=False)
    print(dict(status='prepared', sources=32, total=3200, new=2240, reused=960, jobs=70), flush=True)


class Guard(FullGuard):
    def forward(self, module, args):
        self.state['mdm_calls'] += 1
        if self.state['mdm_calls'] > self.context['sample_cap']*1000: raise RuntimeError('Denoiser call cap')
    def publish(self):
        self.persist()
        if self.context.get('probe'): return
        path = Path(self.plan['analysis_directory'])/'live.json'; live = read(path)
        live.update(progress=self.state, completed_samples=self.context['previous_samples']+self.state['samples'])
        write(path, live)


def load_architecture(plan, job, mean, std):
    state = torch.load(verify(job['checkpoint']), map_location='cpu', weights_only=True)
    assert state['updates'] == 8000 and state['control_config']['reference_mode'] == 'none' and state['adapter_bias_frozen_zero']
    schema = state['checkpoint_schema']
    if job['arm'] in ('MDM', 'absolute'):
        assert schema == 'publication-head-control-v1'
    elif job['arm'] == 'controlnet': assert schema == 'publication-controlnet-imu-v1'
    elif job['arm'] == 'frozen_copy': assert schema == 'publication-frozen-copy-imu-v1' and state['copied_layers_frozen']
    else: raise ValueError('Unknown architecture')
    values = load_ric_model(SimpleNamespace(common=plan['common'], mean=mean, std=std), state, 'cuda:0')
    if job['arm'] in ('controlnet', 'frozen_copy'): values = convert_loaded_model(values, state)
    model = values[0]; model.eval()
    for parameter in model.parameters(): parameter.requires_grad_(False)
    assert all(a.bias is not None and not torch.count_nonzero(a.bias).item() for a in values[2].adapters)
    return values


def worker(plan_path, context_path, output):
    plan, context = read(plan_path), read(context_path); guard = Guard(context, plan)
    try:
        assert artifact(plan_path) == context['plan'] and os.environ.get('CUDA_VISIBLE_DEVICES') == context['gpu_uuid']
        for item in plan['expected_artifacts']: verify(item)
        torch.set_num_threads(2); torch.cuda.set_device(0); torch.cuda.reset_peak_memory_stats()
        torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        job = context['job']; torch.manual_seed(job['training_seed'] or SEEDS[0]); np.random.seed(job['sampling_seed'])
        examples = plan['examples'][:1] if context.get('probe') else plan['examples']
        dataset = read(verify(plan['dataset'])); mean, std = [np.load(verify(dataset[k])).astype(np.float32) for k in ('motion_mean', 'motion_std')]
        model, diffusion, controlled, encoder, original, handles, backbone = load_architecture(plan, job, mean, std)
        model.register_forward_pre_hook(guard.forward); encoder.register_forward_pre_hook(guard.encoder_forward)
        output.mkdir(parents=True, exist_ok=False); cache = {}; data = {}
        for r in examples:
            with np.load(verify(r['input'])) as z:
                data[r['motion_id']] = {k: z[k].copy() for k in ('motion', 'gt', 'imu', 'reference', 'timestamps')}
            data[r['motion_id']].update(text=r['caption'], sensor_mask=np.array([False, False, False, False, True, False]))
        guard.state['phase'] = 'caption_cache'; guard.publish()
        ordered = sorted(dataset['records'], key=lambda r: r['motion_id'])
        with torch.inference_mode():
            for start in range(0, len(ordered), 64):
                records = ordered[start:start+64]; embedding = model.encode_text([r['text'] for r in records]).detach()
                guard.ensure_finite(embedding, 'CLIP cache'); guard.state['caption_batches'] += 1; guard.state['caption_examples'] += len(records)
                for i, r in enumerate(records):
                    if r['motion_id'] in data: cache[r['motion_id']] = embedding[:, i:i+1].clone()
        guided = make_text_imu_guidance_model(model, mode='factorized', branch_execution='batched', bypass_encoder=original); guided.eval()
        rows, features = [], []; guard.state['phase'] = 'sampling'; guard.publish()
        public = ANALYSIS/'cases'/job['id']
        for r in examples:
            started = time.monotonic(); mid = r['motion_id']; item = data[mid]
            condition = dict(item, motion=np.zeros((r['frames'], 263), dtype=np.float32))
            _, y = batch_inputs([condition], [dict(text_present=True, imu_present=job['arm'] != 'MDM')], 'cuda:0')
            y['text_embed'] = cache[mid]
            if job['arm'] == 'MDM': y['imu_control'] = torch.zeros((1, r['frames'], 512), device='cuda:0')
            else:
                with torch.inference_mode(): y['imu_control'], y['imu_condition_present'] = encode_control(encoder, y, mode='none')
            y['imu_control_mode'] = 'none'; y.pop('imu_reference')
            y.update(text_scale=2.5, imu_scale=1., joint_scale=1., backbone_bypass=torch.zeros(1, dtype=torch.bool, device='cuda:0'))
            generated, random = sample_addressed_ddpm(guided, diffusion, y=y, lengths=y['lengths'], case_ids=['publication-head-val-'+mid],
                sample_seed=job['sampling_seed'], backbone_id=plan['common']['backbone']['sha256'], run_guard=guard)
            decoded = backbone.decode_motion(generated); guard.ensure_finite(decoded, 'Decoded motion')
            motion = decoded[0].cpu().numpy(); features.append(generated[0, :, 0].T.cpu().numpy())
            contact = np.rint((item['motion']*std+mean)[:, -4:]).astype(bool)
            metrics = evaluate_motion(motion, item['gt'], 'head'); metrics.update(evaluate_sensor_relative(motion, item['gt'], 'head'))
            metrics = {k: v for k, v in metrics.items() if isinstance(v, (float, int)) and not isinstance(v, bool)}
            metrics.update(quality_proxy(motion, contact))
            path = output/(mid+'.npz')
            np.savez_compressed(path, normalized_humanml263=generated.cpu().numpy(), motion=motion[None], frame_mask=np.ones((1, r['frames']), bool))
            row = dict(arm=job['arm'], training_seed=job['training_seed'], sampling_seed=job['sampling_seed'], motion_id=mid,
                checkpoint=job['checkpoint'], input=r['input'], source=artifact(path), random_plans=random, text_embedding_sha256=array_sha(cache[mid]),
                metrics=metrics, reused=False, sampling_elapsed_seconds=time.monotonic()-started)
            if context.get('probe'):
                old = read(ANALYSIS/'passes'/(job['id']+'.json'))
                reference = next(a for a in old['rows'] if a['motion_id'] == mid)
                with np.load(verify(reference['source'])) as z:
                    ef = float(np.max(np.abs(generated.cpu().numpy().astype(np.float64)-z['normalized_humanml263'])))
                    em = float(np.max(np.abs(motion.astype(np.float64)-z['motion'][0])))
                assert ef <= 2e-5 and em <= 2e-5 and random[0]['random_plan_id'] == reference['random_plans'][0]['random_plan_id']
                assert row['text_embedding_sha256'] == reference['text_embedding_sha256']
                row.update(feature_parity_max_abs=ef, motion_parity_max_abs_m=em, historical_source=reference['source'])
            else: write(public/(mid+'.json'), dict(motion=motion.tolist(), **row))
            rows.append(row); guard.state['samples'] += 1; guard.state['decodes'] += 1; guard.state['active_case'] = mid; guard.publish()
            print(job['id'], mid, guard.state['samples'], '/', len(examples), flush=True)
        guard.state['phase'] = 'semantic_evaluation'; guard.publish()
        evaluator, vectorizer = load_evaluator(plan, torch.device('cpu'))
        means = [mean, std]+[np.load(verify(plan['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean', 'evaluator_std')]
        text, embedding = co_embeddings(evaluator, vectorizer, examples, features, means, guard)
        for i, row in enumerate(rows):
            row.update(embedding=embedding[i].tolist(), text_embedding=text[i].tolist())
            row['metrics']['matching_score'] = float(np.linalg.norm(text[i].astype(np.float64)-embedding[i].astype(np.float64)))
            if context.get('probe'):
                reference = next(r for r in read(ANALYSIS/'passes'/(job['id']+'.json'))['rows'] if r['motion_id'] == row['motion_id'])
                error = float(np.max(np.abs(embedding[i].astype(np.float64)-reference['embedding'])))
                assert error <= 2e-5
                row['semantic_embedding_parity_max_abs'] = error
            write(output/(row['motion_id']+'.json'), row)
            if not context.get('probe'):
                page = read(public/(row['motion_id']+'.json')); page.update(row); write(public/(row['motion_id']+'.json'), page)
        count = len(examples)
        assert guard.state['samples'] == guard.state['decodes'] == count and guard.state['mdm_calls'] == count*1000
        assert guard.state['encoder_calls'] == (0 if job['arm'] == 'MDM' else count)
        assert guard.state['caption_batches'] == 23 and guard.state['caption_examples'] == 1437
        assert guard.state['semantic_batches'] == 1 and model.rot2xyz.calls == 0
        result = dict(**job, rows=rows, SMPL_calls=0, reused=False)
        write(output/'pass.json', result)
        if not context.get('probe'): write(ANALYSIS/'passes'/(job['id']+'.json'), result)
        guard.state.update(status='completed', phase='completed'); guard.publish()
    except BaseException as error:
        guard.state.update(status='failed', failure=dict(type=type(error).__name__, message=str(error))); guard.publish(); raise


def summarize(plan, final):
    passes = [read(p) for p in sorted((ANALYSIS/'passes').glob('*.json'))]; grouped = {}
    for passed in passes:
        for row in passed['rows']: grouped.setdefault((row['arm'], row['training_seed'], row['motion_id']), []).append(row)
    per_condition = []
    for (arm, seed, mid), rows in sorted(grouped.items(), key=lambda p: (p[0][0], p[0][1] or 0, p[0][2])):
        rows.sort(key=lambda r: SAMPLES.index(r['sampling_seed']))
        value = condition_metrics(rows, plan['official_9pairs'])
        if final:
            assert [r['sampling_seed'] for r in rows] == list(SAMPLES)
            motions = []
            for row in rows:
                with np.load(verify(row['source'])) as z: motions.append(z['motion'][0].copy())
            value.update(joint_variation(motions))
        per_condition.append(dict(arm=arm, training_seed=seed, motion_id=mid, metrics=value))
    summary = {}
    for arm in ARMS:
        values = [r for r in per_condition if r['arm'] == arm]; keys = sorted(set().union(*(v['metrics'].keys() for v in values)))
        summary[arm] = {}
        for key in keys:
            if key in ('formal', 'repeats', 'distinct_pairs'): continue
            seed_means = []
            for seed in (None,) if arm == 'MDM' else SEEDS:
                a = [v['metrics'][key] for v in values if v['training_seed'] == seed and v['metrics'].get(key) is not None]
                if a: seed_means.append(dict(training_seed=seed, mean=float(np.mean(a)), sources=len(a)))
            if not seed_means: continue
            source_means = [np.mean([r['metrics'][key] for r in values if r['motion_id'] == mid and r['metrics'].get(key) is not None])
                            for mid in [r['motion_id'] for r in plan['examples']]]
            source_means = [x for x in source_means if np.isfinite(x)]
            summary[arm][key] = dict(mean=float(np.mean([v['mean'] for v in seed_means])),
                training_seed_std=float(np.std([v['mean'] for v in seed_means], ddof=1)) if len(seed_means) > 1 else None,
                per_seed=seed_means, source_bootstrap95CI=bootstrap_means(source_means) if final else None)
    write(ANALYSIS/'summary.json', dict(status='completed' if final else 'partial', summary=summary, per_condition=per_condition,
        counts=dict(passes=len(passes), condition_models=len(per_condition), complete10=sum(v['metrics']['formal'] for v in per_condition)),
        scientific_limits=plan['scientific_limits']))
    live = read(ANALYSIS/'live.json'); live.update(summary=summary, passes=len(passes), completed_condition_models=sum(v['metrics']['formal'] for v in per_condition))
    write(ANALYSIS/'live.json', live)
    with (ANALYSIS/'per_condition.csv').open('w') as stream:
        keys = sorted(set().union(*(v['metrics'].keys() for v in per_condition)))
        writer = csv.DictWriter(stream, fieldnames=['arm', 'training_seed', 'motion_id']+keys); writer.writeheader()
        for row in per_condition: writer.writerow(dict(arm=row['arm'], training_seed=row['training_seed'], motion_id=row['motion_id'], **row['metrics']))


def audit(plan_path):
    plan = read(plan_path); dataset = read(verify(plan['dataset'])); mean, std = [np.load(verify(dataset[k])) for k in ('motion_mean', 'motion_std')]
    inputs = {}
    for r in plan['examples']:
        with np.load(verify(r['input'])) as z: inputs[r['motion_id']] = (z['gt'].copy(), np.rint((z['motion']*std+mean)[:, -4:]).astype(bool))
    seen, noise, scalars = set(), {}, 0
    for path in sorted((ANALYSIS/'passes').glob('*.json')):
        passed = read(path)
        for row in passed['rows']:
            key = (row['arm'], row['training_seed'], row['sampling_seed'], row['motion_id']); assert key not in seen; seen.add(key)
            nkey = (row['sampling_seed'], row['motion_id']); address = row['random_plans'][0]['random_plan_id']
            if nkey in noise: assert noise[nkey] == address
            noise[nkey] = address
            with np.load(verify(row['source'])) as z: motion = z['motion'][0]; assert np.isfinite(motion).all() and z['frame_mask'].all()
            public = read(ANALYSIS/'cases'/passed['id']/(row['motion_id']+'.json'))
            np.testing.assert_array_equal(public['motion'], motion.astype(np.float64))
            assert public['metrics'] == row['metrics'] and public['source'] == row['source']
            gt, contact = inputs[row['motion_id']]
            values = evaluate_motion(motion, gt, 'head'); values.update(evaluate_sensor_relative(motion, gt, 'head')); values.update(quality_proxy(motion, contact))
            for k, v in values.items():
                if k not in row['metrics']: continue
                if v is None: assert row['metrics'][k] is None
                elif isinstance(v, (int, float)): assert np.isclose(v, row['metrics'][k], atol=1e-10, rtol=1e-10); scalars += 1
            embedding = np.array(row['embedding']); text = np.array(row['text_embedding']); assert embedding.shape == text.shape == (512,)
            assert np.isclose(np.linalg.norm(embedding-text), row['metrics']['matching_score'], atol=2e-5, rtol=2e-5)
    assert len(seen) == 3200 and len(noise) == 320
    states = [read(RUN/j['id']/'worker_status.json') for j in plan['jobs']]
    assert sum(s['samples'] for s in states) == 2240 and sum(s['mdm_calls'] for s in states) == 2240000
    summarize(plan, final=True)
    summary = read(ANALYSIS/'summary.json')
    official = runpy.run_path(str(verify(plan['official_metric_source'])))['calculate_multimodality']
    paired = {}
    for arm, reference in [('absolute', 'MDM'), ('controlnet', 'absolute'), ('frozen_copy', 'absolute')]:
        effects = {}
        for key in ['conditional_MM_all_distinct_pairs', 'conditional_MM_official_9pairs',
                    'observed_relative_position_mean_m', 'observed_relative_velocity_RMSE_m_s',
                    'observed_relative_position_mean_m_repeat_std', 'matching_score',
                    'head_relative_spread_RMS_m', 'unobserved_relative_spread_RMS_m']:
            differences = []
            for r in plan['examples']:
                a = [v['metrics'][key] for v in summary['per_condition'] if v['arm'] == arm and v['motion_id'] == r['motion_id']]
                b = [v['metrics'][key] for v in summary['per_condition'] if v['arm'] == reference and v['motion_id'] == r['motion_id']]
                differences.append(float(np.mean(a)-np.mean(b)))
            effects[key] = dict(mean_difference=float(np.mean(differences)), source_bootstrap95CI=bootstrap_means(differences),
                                sources=32, differences=differences)
        paired[arm+'_minus_'+reference] = effects
    write(ANALYSIS/'paired_sources.json', dict(status='passed', pairs=paired, resamples=2000,
        unit='independent source after averaging trained seeds; no multiple-comparison correction'))
    for item in summary['per_condition']:
        rows = [read(ANALYSIS/'passes'/(jid(item['arm'], item['training_seed'], sample)+'.json')) for sample in SAMPLES]
        selected = [next(r for r in p['rows'] if r['motion_id'] == item['motion_id']) for p in rows]
        value = np.asarray([r['embedding'] for r in selected], dtype=np.float64)
        # Independent distance-matrix implementation, not the combinations helper.
        matrix = np.linalg.norm(value[:, None]-value[None], axis=-1)
        assert np.isclose(matrix[np.triu_indices(10, 1)].mean(), item['metrics']['conditional_MM_all_distinct_pairs'], atol=1e-12)
        assert np.isclose(matrix[tuple(np.array(plan['official_9pairs']).T)].mean(), item['metrics']['conditional_MM_official_9pairs'], atol=1e-12)
        np.random.seed(plan['official_pair_seed'])
        assert np.isclose(official(value[None], 9), item['metrics']['conditional_MM_official_9pairs'], atol=1e-12)
    write(ANALYSIS/'audit.json', dict(status='passed', plan=artifact(plan_path), sources=32, samples=3200, new=2240, reused=960,
        paired_noise_groups=320, scalar_replays=scalars, conditional_metric_independent_replays=320, distinct_pairs_per_condition=45,
        training_updates=0, SMPL_calls=0, formal_test=False, active_method_changed=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for arm, color in zip(ARMS, ['#7c53ad', '#086f8c', '#aa4d2a', '#268447']):
        values = []
        for r in plan['examples']:
            selected = [v['metrics'] for v in summary['per_condition'] if v['arm'] == arm and v['motion_id'] == r['motion_id']]
            values.append([np.mean([v[k] for v in selected]) for k in ['conditional_MM_all_distinct_pairs',
                'observed_relative_position_mean_m', 'unobserved_relative_spread_RMS_m']])
        values = np.asarray(values)
        for ax, column in zip(axes, [1, 2]): ax.scatter(values[:, 0], values[:, column]*100, s=20, alpha=.7, label=arm, color=color)
    for ax in axes: ax.set_xlabel('Within-condition full-body embedding distance (45 pairs)'); ax.grid(alpha=.2)
    axes[0].set_ylabel('Head relative error (cm; lower is better)')
    axes[1].set_ylabel('Unobserved joint spread (cm; diagnostic)'); axes[1].legend()
    fig.tight_layout(); fig.savefig(ANALYSIS/'multimodality_control.png', dpi=160); fig.savefig(ANALYSIS/'multimodality_control.pdf'); plt.close(fig)
    report = ['# 固定条件多样性32×10', '', '32个开发验证来源，10个模型（MDM＋三IMU架构各三训练种子），每条件10次，共3200条。960复用，2240新生成，无训练。',
        '', '| 方法 | MM45 | 官方式MM9 | 头部相对误差m | 10次头部误差SD m | Matching | 未观测关节扩散m |', '|---|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        report.append('| '+arm+' | '+' | '.join(f"{summary['summary'][arm][k]['mean']:.6f}" for k in [
            'conditional_MM_all_distinct_pairs', 'conditional_MM_official_9pairs', 'observed_relative_position_mean_m',
            'observed_relative_position_mean_m_repeat_std', 'matching_score', 'unobserved_relative_spread_RMS_m'])+' |')
    report += ['', *plan['scientific_limits']]
    (ANALYSIS/'report.md').write_text('\n'.join(report)+'\n')


def launch(plan_path, probe=False):
    plan = read(plan_path); directory = RUN/'probe' if probe else RUN
    if directory.exists() and not (not probe and list(directory.iterdir()) == [directory/'probe']): raise FileExistsError(directory)
    if not read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']: raise ValueError('GPU authorization required')
    if not probe:
        assert read(RUN/'probe/receipt.json')['status'] == 'passed'
        assert read(ANALYSIS/'startup_delivery.json')['status'] == 'passed'
    directory.mkdir(parents=True, exist_ok=not probe); start = time.monotonic(); completed = []
    jobs = plan['probe_jobs'] if probe else plan['jobs']; uuid = plan['preferred_gpu_uuid']
    deadline = start+(plan['budget']['probe_seconds'] if probe else plan['budget']['absolute_seconds'])
    if not probe:
        live = read(ANALYSIS/'live.json'); live['status'] = 'running'; write(ANALYSIS/'live.json', live)
    try:
        with (Path('/tmp')/('itm-b0-'+uuid+'.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for job in jobs:
                target = directory/job['id']; target.mkdir()
                context = dict(plan=artifact(plan_path), job=job, probe=probe, sample_cap=1 if probe else 32,
                    previous_samples=len(completed)*32, gpu_uuid=uuid, status_path=str(target/'worker_status.json'),
                    deadline_monotonic=min(deadline, time.monotonic()+plan['budget']['per_job_seconds']))
                write(target/'execution.json', context)
                def check():
                    if time.monotonic() >= context['deadline_monotonic']: raise TimeoutError('Parent deadline')
                preflight_gpu(uuid, evidence_dir=target/'preflight', check=check)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),
                    OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', CUBLAS_WORKSPACE_CONFIG=':4096:8')
                command = [sys.executable, str(Path(__file__).resolve()), 'worker', '--plan', str(plan_path), '--context', str(target/'execution.json'), '--output', str(target/'artifacts')]
                with (target/'worker.log').open('x') as log:
                    child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    write(target/'process.json', dict(pid=child.pid, command=command))
                    try: code = child.wait(timeout=max(.01, context['deadline_monotonic']-time.monotonic()))
                    except BaseException: child.kill(); child.wait(); raise
                state = read(target/'worker_status.json')
                if code or state['status'] != 'completed': raise RuntimeError(f'{job["id"]} failed:{code}')
                completed.append(job['id'])
                write(directory/'queue_status.json', dict(status='running', completed_jobs=completed, elapsed_seconds=time.monotonic()-start))
                if not probe: summarize(plan, final=False)
            if probe:
                receipt = dict(status='passed', jobs=10, historical_replay_samples=10, sampling_calls=10000, training_updates=0,
                    max_feature_error=max(r['feature_parity_max_abs'] for j in jobs for r in read(directory/j['id']/'artifacts/pass.json')['rows']),
                    max_motion_error=max(r['motion_parity_max_abs_m'] for j in jobs for r in read(directory/j['id']/'artifacts/pass.json')['rows']),
                    elapsed_seconds=time.monotonic()-start, plan=artifact(plan_path))
                write(directory/'receipt.json', receipt)
            else:
                audit(plan_path)
                out = ROOT/'outputs/itm_rework/protocol/publication_multimodality_delivery_20261019_v1'
                out.mkdir(parents=True)
                command = ['/home/a200/miniconda3/bin/node', str(ROOT/'scripts/check_publication_multimodality_frontend.cjs'), str(out/'browser'), '--completed']
                with (out/'browser.log').open('x') as stream: subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=900)
                write(ANALYSIS/'completion_delivery.json', dict(status='passed', audit=artifact(ANALYSIS/'audit.json'), browser=artifact(out/'browser/browser_check.json')))
                live = read(ANALYSIS/'live.json'); live.update(status='completed', completed_samples=2240, progress=None); write(ANALYSIS/'live.json', live)
            write(directory/'queue_status.json', dict(status='completed', completed_jobs=completed, elapsed_seconds=time.monotonic()-start))
    except BaseException as error:
        failure = dict(type=type(error).__name__, message=str(error))
        write(directory/'queue_status.json', dict(status='failed', completed_jobs=completed, failure=failure, elapsed_seconds=time.monotonic()-start))
        live = read(ANALYSIS/'live.json'); live.update(status='failed', failure=failure); write(ANALYSIS/'live.json', live); raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare', 'probe', 'execute', 'worker', 'audit'])
    parser.add_argument('--plan', type=Path, default=PROTOCOL/'plan.json'); parser.add_argument('--context', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare': prepare()
    elif args.action in ('probe', 'execute'): launch(args.plan.resolve(), args.action == 'probe')
    elif args.action == 'worker': worker(args.plan.resolve(), args.context.resolve(), args.output.resolve())
    else: audit(args.plan.resolve())
