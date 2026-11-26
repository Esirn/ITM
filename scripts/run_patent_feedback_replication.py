"""Paired 32-source checkpoint followed by full 157-source, three-weight validation."""
import argparse
import fcntl
import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from observable_text_night_common_20261106 import signature
from run_paired_challenges_20261120 import (
    BASE, HISTORY, ROOT, artifact, batch_inputs, co_embeddings, compact, configured,
    controller, convert_loaded_model, edited_metrics, encode_control, load_data,
    load_evaluator, load_ric_model, make_text_imu_guidance_model, read,
    recover_from_ric_torch, sample_feedback_ddpm, verify,
)

OUT = ROOT / 'outputs/itm_rework/analysis/patent-feedback-20261123-v1'
PREVIOUS = ROOT / 'outputs/itm_rework/analysis/paired-challenges-20261120-v1'
ARMS = ('strong', 'm1', 'weaker_m1', 'smooth')
SEEDS = (20261012, 20261013, 20261014)
DRAW = 20261112
GPU = 'GPU-43c2f925-db05-c655-bb46-25196d0627d6'
KEYS = ('head_acceleration_RMSE_m_s2', 'jerk_absolute_m_s3', 'matching_score',
        'height_contact_horizontal_speed_proxy_m_s', 'height_contact_coverage')
class Counter:
    def __init__(self):
        self.state = {'semantic_batches': 0}

    def check(self):
        pass


def summary(rows, ids):
    indexed = {(r['mid'], r['arm']): r['metrics'] for r in rows}
    complete = [i for i in ids if all((i, arm) in indexed for arm in ARMS)]
    if not complete:
        return {'n': 0}
    comparable = {k:[i for i in complete if all(indexed[i, a][k] is not None for a in ARMS)]
                  for k in KEYS}
    means = {arm:{k:float(np.mean([indexed[i, arm][k] for i in comparable[k]]))
                    if comparable[k] else None for k in KEYS} for arm in ARMS}
    rng = np.random.default_rng(20261123)
    ix = rng.integers(len(complete), size=(5000, len(complete)))
    paired = {}
    for arm in ARMS[:-1]:
        paired[arm] = {}
        for k in KEYS[:3]:
            d = np.array([indexed[i, 'smooth'][k] - indexed[i, arm][k] for i in complete])
            paired[arm][k] = dict(mean=float(d.mean()), ci95=np.quantile(d[ix].mean(1), [.025, .975]).tolist())
    return dict(n=len(complete), comparable_sources={k:len(v) for k,v in comparable.items()}, means=means, smooth_minus=paired)


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def run(out=OUT,draw=DRAW,gpu=GPU):
    old = read(BASE)
    assert os.environ['CUDA_VISIBLE_DEVICES'] == gpu
    main = old['main_ids']
    ids = main + sorted(set(old['native_by_id']) - set(main))
    assert len(set(main)) == 32 and len(ids) == 157
    assert len({old['native_by_id'][i]['source_group_id'] for i in ids}) == len(ids)
    prior = read(PREVIOUS / 'plan.json')
    assert prior['source_plan'] == artifact(BASE) and prior['model'] == old['model_by_seed'][str(SEEDS[0])]
    assert prior['training_seed'] == SEEDS[0] and prior['sampling_seed'] == DRAW
    assert prior['settings'] == old['settings'] and prior['smooth_seconds'] == .025
    previous = {t['motion_id']: t for t in prior['tasks'] if t['group'] == 'native'}
    assert set(previous) == set(main[:8])
    for mid, task in previous.items():
        assert all(task[k] == old['native_by_id'][mid][k] for k in ('caption', 'input', 'text_condition_key'))
    if draw != DRAW:
        previous = {}
    registry_file = BASE.parent/'registry_seed.json'
    registry = read(registry_file) if draw != DRAW else {}
    cache = {}
    inputs = []
    for seed in SEEDS:
        prefix = 'full-m1' if draw == DRAW else 'full-repeat'
        cache[seed] = {}
        for arm in ARMS[:2]:
            path = HISTORY/f'{prefix}-{seed}-{draw}'/'passes'/(arm+'.json')
            candidates = {}
            if path.is_file():
                inputs.append(artifact(path))
                candidates = {r['motion_id']:r for r in read(path)['rows']}
            rows = {}
            for mid in ids:
                task = old['native_by_id'][mid]
                key = signature(old,seed,draw,task,arm)
                r = candidates.get(mid, registry.get(key))
                if r is None: continue
                assert (r['motion_id'],r['training_seed'],r['sampling_seed'],r['arm']) == (mid,seed,draw,arm)
                assert r['checkpoint']==old['model_by_seed'][str(seed)]['checkpoint']
                assert r['random_plan_id']==old['noise_ids'][f'{seed}-{draw}'][mid]
                assert r['text_embedding_sha256']==task['text_condition_key']
                verify(r['source'])
                rows[mid]=r
            cache[seed][arm]=rows
    planned_new = 1884 - sum(len(rows) for by_arm in cache.values() for rows in by_arm.values()) - 2*len(previous)
    plan = dict(base=artifact(BASE), previous=artifact(PREVIOUS/'plan.json'), code=artifact(Path(__file__)),
                models=old['model_by_seed'], arms=ARMS, seeds=SEEDS, draw=draw, stage32=main,
                design8=main[:8], other24=main[8:], validation=ids, settings=old['settings'],
                smooth_seconds=.025, weak_strength=.20, planned_new=planned_new, physical_gpu=gpu)
    if draw != DRAW:
        plan.update(cache_inputs=inputs, registry=artifact(registry_file))
    planfile = out/'plan.json'
    if planfile.exists():
        frozen = read(planfile)
        current = json.loads(json.dumps(plan))
        if frozen != current:
            initial = artifact(out/'initial-runner.py')
            if frozen['code']['sha256'] != initial['sha256'] or dict(frozen, code=current['code']) != current:
                raise ValueError('Existing run identity differs')
            revision = dict(parent=artifact(planfile), code=current['code'], original=initial,
                            reason='Skip unavailable contact speed on common valid sources; sampling unchanged.')
            receipt = out/'aggregation-v2.json'
            if receipt.exists() and read(receipt) != revision:
                raise ValueError('Existing aggregation revision differs')
            compact(receipt, revision)
    else:
        compact(planfile, plan)
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    data, mean, std, cal = load_data(old)
    evaluator, vectorizer = load_evaluator(old, torch.device('cpu'))
    means = [mean, std] + [np.load(verify(old['semantic_assets'][k])).astype(np.float32)
                            for k in ('evaluator_mean', 'evaluator_std')]
    with np.load(verify(old['text_cache'])) as z:
        texts = dict(zip(z['ids'].tolist(), z['text'].copy()))
    progress = dict(status='running', total=1884, planned_new=planned_new, finished=0, generated=0, reused=0)
    all_rows = {}
    prior_progress = read(out/'progress.json') if (out/'progress.json').exists() else {}
    prior_speed = prior_progress.get('seconds_per_new')
    seconds = [prior_speed] if prior_speed else []
    for seed in SEEDS:
        model_record = plan['models'][str(seed)]
        state = torch.load(verify(model_record['checkpoint']), map_location='cpu', weights_only=True)
        loaded = load_ric_model(SimpleNamespace(common=old['common'], mean=mean, std=std), state, 'cuda:0')
        model, diffusion, _, encoder, original, _, backbone = convert_loaded_model(loaded, state)
        guided = make_text_imu_guidance_model(model, mode='factorized', branch_execution='batched', bypass_encoder=original).eval()
        cached = cache[seed]
        seedout = out/str(seed)
        tasks = [dict(old['native_by_id'][i], group='native', task_id=i+'_native') for i in ids]
        rows = []
        all_rows[seed] = rows
        for index, task in enumerate(tasks):
            if shutil.disk_usage(out).free < 750*1024**2:
                raise OSError('Less than 750 MiB of output space left')
            mid = task['motion_id']
            item = data[mid]
            _, y = batch_inputs([configured(dict(item, text=task['caption']), 'head', inference=True)],
                                [dict(text_present=True, imu_present=True)], 'cuda:0')
            with torch.no_grad():
                y['text_embed'] = torch.from_numpy(texts[mid])[None,None].cuda()
                y['imu_control'], y['imu_condition_present'] = encode_control(encoder,y,mode='none')
            del y['imu'], y['imu_reference']
            y.update(imu_control_mode='none', imu_scale=1., text_scale=2.5, joint_scale=2.5,
                     backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
            expected = old['noise_ids'][f'{seed}-{draw}'][mid]
            for arm in ARMS:
                start = time.monotonic()
                target = seedout/arm/(task['task_id']+'.json')
                reuse = mid in cached.get(arm,{}) or (seed == SEEDS[0] and mid in previous)
                if target.exists():
                    case = read(target)
                    assert case['noise_id'] == expected and case['checkpoint'] == model_record['checkpoint']
                    verify(case['source'])
                    metrics = case['metrics']
                else:
                    if mid in cached.get(arm,{}):
                        r = cached[arm][mid]
                        assert (r['training_seed'],r['sampling_seed'],r['text_embedding_sha256']) == (seed,draw,task['text_condition_key'])
                        assert r['random_plan_id'] == expected and r['checkpoint'] == model_record['checkpoint']
                        source = r['source']
                        with np.load(verify(source)) as z:
                            f = z['normalized_humanml263'][0,:,0].T.copy()
                            reference_motion = z['motion'][0].copy()
                        trace = r.get('feedback_trace',[])
                    elif reuse:
                        p = read(PREVIOUS/arm/(task['task_id']+'.json'))
                        assert p['noise_id'] == expected
                        source, trace = p['source'], p['trace']
                        with np.load(verify(source)) as z:
                            f = z['normalized'].copy()
                        reference_motion = np.asarray(p['motion'])
                    else:
                        fb = controller(arm, dict(timestamps=item['timestamps'], orientation=item['orientation'][:,4],
                            acceleration=item['acceleration'][:,4], lever=cal['lever_m'][4], mean=mean, std=std,
                            device='cuda:0', tolerance_m_s2=cal['thresholds_m_s2'][4],
                            **{k:v for k,v in old['settings'].items() if k!='feedback_steps'}))
                        pred, noise = sample_feedback_ddpm(guided,diffusion,y=y,lengths=y['lengths'],
                            case_ids=['publication-head-val-'+mid],sample_seed=draw,
                            backbone_id=old['common']['backbone']['sha256'],feedback=fb)
                        assert noise[0]['random_plan_id']==expected
                        f = pred[0,:,0].T.cpu().numpy()
                        reference_motion = backbone.decode_motion(pred)[0].detach().cpu().numpy()
                        trace = fb.trace if fb is not None else []
                        fp = seedout/'features'/arm/(mid+'.npz')
                        fp.parent.mkdir(exist_ok=True,parents=True)
                        np.savez_compressed(fp,normalized=f)
                        source = artifact(fp)
                    motion = recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy()
                    np.testing.assert_allclose(motion,reference_motion,atol=2e-5,rtol=0)
                    metrics, curves, positions = edited_metrics(motion,item,cal)
                    te, me = co_embeddings(evaluator,vectorizer,[task],[f],means,Counter())
                    metrics['matching_score'] = float(np.linalg.norm(te-me))
                    metrics['feedback_operations'] = sum(bool(t['applied']) for t in trace)
                    metrics['max_displacement_m'] = max((t['displacement_max_m'] for t in trace),default=0.)
                    compact(target,dict(motion=motion.tolist(),sensor_positions=positions.tolist(),
                        metrics=metrics,sensor_curves=curves,trace=trace,source=source,
                        noise_id=expected,checkpoint=model_record['checkpoint']))
                    if not reuse:
                        seconds.append(time.monotonic()-start)
                rows.append(dict(task_id=task['task_id'],group='native',mid=mid,arm=arm,metrics=metrics))
                progress['finished'] += 1
                progress['reused' if reuse else 'generated'] += 1
                if arm != ARMS[-1]:
                    continue
                remaining = planned_new-progress['generated']
                speed = float(np.mean(seconds[-40:])) if seconds else None
                eta = round(speed*remaining) if speed else None
                stage = '32来源复核' if seed==SEEDS[0] and index<32 else '157来源三权重复核'
                progress.update(stage=stage,updated=now(),seed=seed,source=mid,seconds_per_new=speed,
                                eta_seconds=eta,eta_stage32_seconds=round(speed*sum(1 for i in main[index+1:] for a in ARMS if i not in cached.get(a,{}) and not (i in previous and a in ARMS[2:]))) if speed and stage=='32来源复核' else None)
                compact(out/'progress.json',progress)
                compact(seedout/'live.json',dict(status='completed' if index==156 else 'running',
                    tasks=tasks[:index+1],arms={'native':ARMS},rows=rows,progress=dict(progress)))
                eta_text = f'{eta//3600}h{eta%3600//60:02d}m' if eta is not None else 'warming up'
                stage_eta = progress['eta_stage32_seconds']
                print(f"{now()} {stage} seed={seed} source={index+1}/157 {mid} outputs={progress['finished']}/1884 GPU={progress['generated']}/{planned_new} reuse={progress['reused']} ETA(all)={eta_text} ETA(32)={stage_eta}s",flush=True)
            if seed==SEEDS[0] and index==31:
                compact(out/'stage32.json',{k:summary(rows,part) for k,part in [('original8',main[:8]),('additional24',main[8:]),('all32',main)]})
            if index==156:
                compact(seedout/'summary.json',summary(rows,ids))
        del guided, model, encoder, original, backbone, loaded, state, diffusion
        torch.cuda.empty_cache()
    by_seed = {s:{(r['mid'],r['arm']):r['metrics'] for r in rr} for s,rr in all_rows.items()}
    pooled = [dict(mid=i,arm=a,metrics={k:float(np.mean([v[i,a][k] for v in by_seed.values()])) if all(v[i,a][k] is not None for v in by_seed.values()) else None for k in KEYS}) for i in ids for a in ARMS]
    compact(out/'summary.json',dict(source_level_training_seed_average=summary(pooled,ids),sources=157,training_seeds=SEEDS,sampling_seed=draw))
    progress.update(status='completed',updated=now(),eta_seconds=0)
    compact(out/'progress.json',progress)
    print(f'{now()} COMPLETED 1884/1884',flush=True)



def combine_draws():
    """Publish one source-paired estimate once all nine train/draw cells are complete."""
    dirs = [OUT] + [OUT.parent/f'patent-head-draw-{d}-20261126-v1' for d in (20261113,20261114)]
    if not all((d/'summary.json').is_file() for d in dirs):
        return
    ids = read(OUT/'plan.json')['validation']
    cells = []
    for d in dirs:
        assert read(d/'plan.json')['validation'] == ids
        for seed in SEEDS:
            live=read(d/str(seed)/'live.json')
            assert live['status']=='completed'
            table={(r['mid'],r['arm']):r['metrics'] for r in live['rows']}
            assert len(table)==157*4
            cells.append(table)
    pooled=[]
    for mid in ids:
        for arm in ARMS:
            metrics={}
            for k in KEYS:
                values=[c[mid,arm][k] for c in cells]
                metrics[k]=float(np.mean(values)) if None not in values else None
            pooled.append(dict(mid=mid,arm=arm,metrics=metrics))
    dest=OUT.parent/'patent-head-all-draws-20261126-v1'
    dest.mkdir(exist_ok=True)
    with (dest/'aggregate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        compact(dest/'summary.json',dict(all157=summary(pooled,ids),training_seeds=SEEDS,
                sampling_seeds=[DRAW,20261113,20261114],inputs=[artifact(d/'summary.json') for d in dirs]))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--draw',type=int,choices=(DRAW,20261113,20261114),default=DRAW)
    draw=parser.parse_args().draw
    out=OUT if draw==DRAW else OUT.parent/f'patent-head-draw-{draw}-20261126-v1'
    gpu='GPU-d37bc466-7ddc-4a40-e1e6-952a58d89004' if draw==20261113 else GPU
    out.mkdir(parents=True,exist_ok=True)
    with open('/tmp/itm-b0-'+gpu+'.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not ((out/'summary.json').exists() and read(out/'progress.json')['status']=='completed'):
            try:
                print(f'{now()} Starting preflight for draw {draw}',flush=True)
                run(out,draw,gpu)
            except Exception as exc:
                path=out/'progress.json'
                compact(path,dict(read(path) if path.exists() else {},status='failed',updated=now(),error=repr(exc)))
                raise
        if draw!=DRAW:
            combine_draws()
