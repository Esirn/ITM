"""Paired effect of adding a real validation sequence of synthetic forearm IMUs to arm-only prompts."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic

import numpy as np
import torch

import probe_arm_clause_order_20261201 as order
from run_arm_text_probe_20261201 import artifact, compact, dose, factorial, kinematics, prior, read, verify

OUT = prior.OUT.parent / 'arm-imu-pairing-20261201-v1'
METHODS = {'off': 0., 'half': .5}
FIELDS = ('both_repeat', 'bilateral_peaks', 'bilateral_range', 'torso_wrist_speed',
          'left_rmse', 'right_rmse', 'mean_side_rmse', 'relative_accel_rmse', 'jerk')


def prepare():
    parent = read(prior.OUT / 'plan.json')
    previous = read(order.OUT / 'plan.json')
    pub = read(verify(parent['publication']))
    tasks = {task['motion_id']: task for task in pub['examples']}
    ids = parent['ids'][64:96]
    assert len({tasks[mid]['source_group_id'] for mid in ids}) == 32
    assert set(ids).isdisjoint(parent['first32'] + previous['ids'])
    prompts = {k.removeprefix('alone_'): v for k, v in previous['prompts'].items() if k.startswith('alone_')}
    assert len(prompts) == 4
    plan = dict(ids=ids, review_ids=ids, methods=METHODS, prompts=prompts, job=previous['job'], samples=256,
                calibration=parent['calibration'], parent=artifact(prior.OUT/'plan.json'),
                prior_text_probe=artifact(order.OUT/'plan.json'), publication=parent['publication'],
                runner=artifact(Path(__file__)), measurement=artifact(Path(factorial.study.timing.__file__)),
                text_metrics=artifact(Path(order.first.__file__)), sampler=artifact(Path(dose.__file__)),
                primary='On minus off, paired source bootstrap: repeat success for raise, torso wrist speed for side, mean left/right sensor RMSE per request. Average the two wordings within source first.',
                positive_control='IMU off: for each wording, raise minus side must have positive lower 95% source bootstrap bounds on both range and minimum peak count.',
                secondary='Report text contrasts at both IMU settings and their interaction, per-wording estimates, jerk, left/right and differential sensor RMSE. No sample-level conflict labels.')
    path = OUT/'plan.json'
    if path.exists() and read(path) != plan:
        raise ValueError('Existing plan differs')
    compact(path, plan)


def summarize(plan):
    rows = [read(OUT/'records'/(mid+'.json'))['metrics'] for mid in plan['ids']]
    tags = list(plan['prompts'])
    cells = {tag: {method: {k: float(np.mean([row[tag][method][k] for row in rows])) for k in FIELDS}
                   for method in METHODS} for tag in tags}

    def paired(terms):
        return {k: factorial.interval([sum(weight*row[tag][method][k] for tag, method, weight in terms)
                                       for row in rows]) for k in FIELDS}

    imu = {}
    for request in ('raise', 'side'):
        for form in ('a', 'b', 'pooled'):
            forms = ('a', 'b') if form == 'pooled' else (form,)
            terms = [(f'{f}_{request}', method, sign/len(forms)) for f in forms
                     for method, sign in [('half', 1.), ('off', -1.)]]
            imu[form+'_'+request] = paired(terms)
    text = {}
    for form in ('a', 'b'):
        for method in METHODS:
            text[form+'_'+method] = paired([(form+'_raise', method, 1.), (form+'_side', method, -1.)])
    gate = all(text[f+'_off'][k]['ci95'][0] > 0 for f in ('a','b') for k in ('bilateral_range','bilateral_peaks'))
    interaction = paired([(f+'_'+req, method, a*b/2) for f in ('a', 'b') for req,a in [('raise',1),('side',-1)]
                          for method,b in [('half',1),('off',-1)]])
    compact(OUT/'summary.json', dict(n=len(rows), cells=cells, imu_effect=imu, text_effect=text,
                                     interaction=interaction, positive_control_passed=gate))


def run(plan, gpu):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pub, base, norm, mean, std, _, cal = prior.assets()
    assert base['calibration'] == plan['calibration']
    tasks = {t['motion_id']: t for t in pub['examples']}
    job = plan['job']
    refs = read(verify(job['references']))
    model, diff, encoder, _ = prior.load_model(pub, job, mean, std, 'cuda:0')
    embed = {tag: model.encode_text([caption])[0,0].cpu().numpy() for tag, caption in plan['prompts'].items()}
    assert len({v.tobytes() for v in embed.values()}) == 4
    start = monotonic()
    done = 0
    ids = plan['ids'][gpu::2]
    total = len(ids)*len(embed)*len(METHODS)
    progress_path = OUT/str(gpu)/'progress.json'
    for mid in ids:
        task = tasks[mid]
        item = prior.read_item(task)
        noise = refs[mid]['noise']
        row = {}
        for tag, caption in plan['prompts'].items():
            metrics, clips = {}, {}
            for method, strength in METHODS.items():
                path = OUT/'features'/mid/(tag+'_'+method+'.npz')
                if not path.exists():
                    if shutil.disk_usage(OUT).free < 700*1024**2:
                        raise OSError('Insufficient disk space')
                    enabled = method == 'half'
                    y = prior.conditions(item, norm, dict(task, caption=caption), embed[tag],
                                         'paired' if enabled else 'off', encoder, 'cuda:0')
                    assert bool(y['imu_condition_present'].item()) == enabled
                    feature = dose.sample(model, diff, y, mid, strength, pub, job, noise)
                    assert feature.shape == (len(item['gt']),263) and np.isfinite(feature).all()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp, normalized=feature, noise=noise, caption=caption, method=method)
                    tmp.replace(path)
                else:
                    with np.load(path) as z:
                        assert (str(z['noise']), str(z['caption']), str(z['method'])) == (noise, caption, method)
                        feature = z['normalized']
                motion, sensed = factorial.study.timing.evaluate(feature, mean, std, item, cal)
                values = dict(sensed, **kinematics(motion))
                values['mean_side_rmse'] = (sensed['left_rmse']+sensed['right_rmse'])/2
                metrics[method] = {k: values[k] for k in FIELDS}
                assert all(np.isfinite(v) for v in metrics[method].values())
                clips[method] = motion.round(4).tolist()
                done += 1
                if method == 'half':
                    compact(OUT/tag/'review'/(mid+'.json'), dict(mid=mid, caption=caption, metrics=metrics,
                            gt=item['gt'].round(4).tolist(), motions=clips))
                eta = round((monotonic()-start)*(total-done)/done)
                status = dict(done=done,total=total,eta_seconds=eta,status='running',updated=prior.now().isoformat(),
                              mid=mid, prompt=tag, method=method)
                compact(progress_path, status)
                print(status['updated'], mid, tag, method, f'{done}/{total} ETA {eta}s', flush=True)
            row[tag] = metrics
        compact(OUT/'records'/(mid+'.json'), dict(mid=mid, source_group=task['source_group_id'], noise=noise,
                input=task['input'], metrics=row))
    compact(progress_path, dict(status,status='completed'))
    with (OUT/'merge.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if all((OUT/'records'/(mid+'.json')).exists() for mid in plan['ids']):
            summarize(plan)


def worker(gpu):
    plan = read(OUT/'plan.json')
    for k in ('runner','measurement','text_metrics','sampler','parent','prior_text_probe','publication','calibration'):
        verify(plan[k])
    uuid = factorial.dev.GPU[gpu]
    assert os.environ['CUDA_VISIBLE_DEVICES'] == uuid
    with open('/tmp/itm-b0-'+uuid+'.lock','a') as lock, torch.inference_mode():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if uuid in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines():
            raise RuntimeError('GPU occupied')
        path = OUT/str(gpu)/'progress.json'
        compact(path, dict(done=0,total=128,status='loading',eta_seconds=None))
        try:
            run(plan,gpu)
        except Exception as err:
            compact(path,dict(read(path),status='stopped',error=repr(err)))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare','0','1'])
    action = parser.parse_args().action
    if action == 'prepare':
        prepare()
    else:
        worker(int(action))
