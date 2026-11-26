"""Matched validation of shared-body versus side-specific forearm feedback."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from itm.models import dual_forearm_feedback
from itm.models.dual_forearm_feedback import DualForearmFeedback
from itm.models.inertial_sampling_feedback_20261105 import FEEDBACK_STEPS, sample_feedback_ddpm
from run_forearm_factorial_20261124 import DRAW, KEYS, UUID
from run_patent_forearm_overnight import (
    OUT as PRIOR, Counter, artifact, assets, co_embeddings, compact, conditions, load_evaluator,
    load_model, measurement, now, read, read_item, recover_from_ric_torch, verify,
)

GPUS = {'shared': UUID['side'], 'local': UUID['channel']}
FIELDS = (*KEYS, 'relative_accel_rmse')
OUT = PRIOR.parent / 'patent-forearm-feedback-20261126-v1'


def side_difference(motion, item, cal):
    from imu_observation_metrics_20261103_v3 import PRIMARY_OPERATOR, reconstruct_acceleration
    residuals = []
    for side in range(2):
        a, valid = reconstruct_acceleration(motion[:, 18 + side], item['orientation'][:, side],
            item['timestamps'].astype(float), cal['lever_m'][side], PRIMARY_OPERATOR)
        residuals.append((a - item['acceleration'][:, side])[valid])
    delta = residuals[0] - residuals[1]
    return float(np.sqrt(np.mean(np.sum(delta**2, axis=-1))))


def summarize(groups, ids, arms):
    values = np.array([[[[group[mid][arm][key] for key in FIELDS] for arm in arms]
                        for mid in ids] for group in groups]).mean(0)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite metric')
    index = np.random.default_rng(20261126).integers(len(ids), size=(5000, len(ids)))
    effects = {}
    for a in range(len(arms)):
        for b in range(a):
            delta = values[:, a] - values[:, b]
            limits = np.quantile(delta[index].mean(1), [.025, .975], axis=0)
            effects[arms[a] + '_minus_' + arms[b]] = {
                k: dict(mean=float(delta[:, i].mean()), ci95=limits[:, i].tolist()) for i, k in enumerate(FIELDS)}
    return dict(n=len(ids), weights=len(groups), means={arm:dict(zip(FIELDS, values[:, i].mean(0).tolist()))
                for i, arm in enumerate(arms)}, effects=effects)


def baseline(job, mid, noise):
    records = read(PRIOR/'jobs'/job['id']/'records'/(mid+'.json'))
    row, = [r for r in records if r['arm']=='paired']
    if (row['mid'], row['noise'], row['checkpoint']) != (mid, noise, job['checkpoint']):
        raise ValueError('Unmatched control')
    with np.load(verify(row['source'])) as z:
        return row, z['normalized_humanml263'][0, :, 0].T.copy(), z['motion'][0].copy()


def combine(plan):
    with open(OUT/'combine.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not all((OUT/m/'summary.json').exists() for m in GPUS):
            return
        groups = []
        for job in plan['jobs']:
            merged = {}
            for mid in plan['ids']:
                pair = [read(OUT/m/job['id']/'records'/(mid+'.json')) for m in GPUS]
                a, b = pair
                if any(a[k] != b[k] for k in ('baseline', 'noise', 'checkpoint', 'mid')):
                    raise ValueError('Cross-device pairing failed')
                merged[mid] = dict(paired=a['baseline'], shared=a['metrics'], local=b['metrics'])
            groups.append(merged)
        arms = ('paired','shared','local')
        compact(OUT/'summary.json', {name:summarize(groups, ids, arms) for name, ids in
            [('all157', plan['ids']), ('asymmetric40', plan['asymmetric40'])]})


def run(mode, out):
    parent = read(PRIOR/'plan.json')
    jobs = [j for j in parent['jobs'] if j['sampling_seed']==DRAW]
    ids = parent['ids']
    pub, _, norm, mean, std, texts, cal = assets()
    tasks = {r['motion_id']:r for r in pub['examples']}
    assert len(ids)==len({tasks[i]['source_group_id'] for i in ids})==157 and len(jobs)==3
    plan = dict(mode=mode, parent=artifact(PRIOR/'plan.json'), ids=ids, jobs=jobs,
                asymmetric40=parent['asymmetric40'], draw=DRAW, gpu=GPUS[mode],
                runner=artifact(Path(__file__)), feedback=artifact(Path(dual_forearm_feedback.__file__)),
                feedback_steps=list(FEEDBACK_STEPS), smoothing_seconds=.025, strength=.25, cap_m=.05)
    if (out/'plan.json').exists() and read(out/'plan.json') != plan:
        raise ValueError('Run identity changed')
    compact(out/'plan.json', plan)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    evaluator, vec = load_evaluator(pub, torch.device('cpu'))
    means = [mean, std] + [np.load(verify(pub['semantic_assets'][k])).astype(np.float32)
                           for k in ('evaluator_mean', 'evaluator_std')]
    total = len(jobs)*len(ids)
    count, groups, times = 0, [], []
    for pos, job in enumerate(jobs):
        model, diff, encoder, backbone = load_model(pub, job, mean, std, 'cuda:0')
        refs = read(verify(job['references']))
        group = {}
        for idx, mid in enumerate(ids, 1):
            path = out/job['id']/'records'/(mid+'.json')
            noise = refs[mid]['noise']
            if path.exists():
                row = read(path)
                assert (row['mid'], row['noise'], row['checkpoint']) == (mid, noise, job['checkpoint'])
                verify(row['source'])
            else:
                if shutil.disk_usage(out).free < 1024**3:
                    raise OSError('Less than 1 GiB free')
                task = tasks[mid]
                item = read_item(task)
                cached, original, control = baseline(job, mid, noise)
                bmetrics = {k:cached['metrics'][k] for k in KEYS}
                bmetrics['relative_accel_rmse'] = side_difference(control, item, cal)
                y = conditions(item, norm, task, texts[mid], 'paired', encoder, 'cuda:0')
                kwargs = dict(y=y, lengths=y['lengths'], case_ids=['publication-head-val-'+mid],
                              sample_seed=DRAW, backbone_id=pub['common']['backbone']['sha256'])
                if idx==1:
                    replay, rng = sample_feedback_ddpm(model, diff, **kwargs)
                    assert rng[0]['random_plan_id']==noise
                    difference = float(np.max(np.abs(replay[0,:,0].T.cpu().numpy()-original)))
                    if difference > 3e-4:
                        raise ValueError(f'No-feedback replay differs by {difference}')
                    compact(out/job['id']/'replay.json', dict(mid=mid,max_abs_normalized=difference,noise=noise))
                start = time.monotonic()
                feedback = DualForearmFeedback(mode, item, cal, mean, std, 'cuda:0')
                pred, rng = sample_feedback_ddpm(model, diff, feedback=feedback, **kwargs)
                assert rng[0]['random_plan_id']==noise and len(feedback.trace)==len(FEEDBACK_STEPS)
                f = pred[0,:,0].T.cpu().numpy()
                motion = backbone.decode_motion(pred)[0].detach().cpu().numpy()
                np.testing.assert_allclose(recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy(), motion,
                                           atol=2e-5, rtol=0)
                met, curves = measurement(motion, item, cal)
                te, me = co_embeddings(evaluator, vec, [task], [f], means, Counter())
                met['matching'] = float(np.linalg.norm(te-me))
                met['relative_accel_rmse'] = side_difference(motion, item, cal)
                feature = out/job['id']/'features'/(mid+'.npz')
                feature.parent.mkdir(exist_ok=True, parents=True)
                np.savez_compressed(feature, normalized=f)
                row = dict(mid=mid, noise=noise, checkpoint=job['checkpoint'], source=artifact(feature),
                           control=cached['source'], metrics={k:met[k] for k in FIELDS},
                           baseline=bmetrics, trace=feedback.trace)
                if pos==0:
                    _, ctrl_curves = measurement(control, item, cal)
                    clips = {'paired':dict(metrics=bmetrics, motion=control.round(4).tolist(), curves=ctrl_curves),
                             mode:dict(metrics=met, motion=motion.round(4).tolist(), curves=curves)}
                    compact(out/'review'/(mid+'.json'), dict(mid=mid, caption=task['caption'],
                            gt=item['gt'].round(4).tolist(), clips=clips))
                compact(path, row)
                times.append(time.monotonic()-start)
            group[mid] = {'paired':row['baseline'], mode:row['metrics']}
            count += 1
            if pos==0:
                compact(out/'review_index.json', dict(ids=ids[:idx]))
                if idx==32:
                    compact(out/'first32.json', summarize([group], ids[:32], ('paired', mode)))
            eta = round(np.mean(times[-32:])*(total-count)) if times else None
            status = dict(status='running', job=job['id'], finished=count*2, total=total*2,
                          generated=count, planned_new=total, eta_seconds=eta, updated=now().isoformat(timespec='seconds'))
            compact(out/'progress.json', status)
            print(status['updated'], job['id'], mid, f'{count}/{total}, ETA {eta}s', flush=True)
        groups.append(group)
        compact(out/job['id']/'summary.json', summarize([group], ids, ('paired', mode)))
        del model, diff, encoder, backbone
        torch.cuda.empty_cache()
    compact(out/'summary.json', {k:summarize(groups, sub, ('paired', mode)) for k,sub in
            [('all157',ids), ('asymmetric40',parent['asymmetric40'])]})
    combine(plan)
    compact(out/'progress.json', dict(status, status='completed', eta_seconds=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=GPUS)
    mode = parser.parse_args().mode
    out = OUT/mode
    out.mkdir(exist_ok=True, parents=True)
    assert os.environ['CUDA_VISIBLE_DEVICES']==GPUS[mode]
    torch.set_num_threads(2)
    with open('/tmp/itm-b0-'+GPUS[mode]+'.lock','a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out/'progress.json').exists() and read(out/'progress.json')['status']=='completed':
            return
        apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
        if GPUS[mode] in apps.splitlines():
            raise RuntimeError('Physical GPU already occupied')
        progress = dict(status='loading', finished=0, total=942, generated=0, planned_new=471,
                        updated=now().isoformat(timespec='seconds'))
        compact(out/'progress.json', progress)
        try:
            run(mode, out)
        except Exception as exc:
            compact(out/'progress.json', dict(read(out/'progress.json'), status='failed', error=repr(exc)))
            raise


if __name__=='__main__':
    main()
