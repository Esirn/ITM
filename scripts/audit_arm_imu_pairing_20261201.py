"""Check archived features against the viewer and compute source-action strata for the arm-only experiment."""
import argparse
from pathlib import Path

import numpy as np
import torch

from audit_arm_text_motion_20261201 import diagnostics
import run_arm_imu_pairing_20261201 as run
from run_arm_text_probe_20261201 import artifact, compact, factorial, kinematics, prior, read, verify


def audit(partial):
    plan = read(run.OUT/'plan.json')
    pub, _, _, mean, std, _, cal = prior.assets()
    tasks = {row['motion_id']: row for row in pub['examples']}
    refs = read(verify(plan['job']['references']))
    ids = [mid for mid in plan['ids'] if (run.OUT/'records'/(mid+'.json')).exists()]
    if not partial and len(ids) != 32:
        raise ValueError('Require 32 complete sources')
    cache = {}
    receipts = []
    frames = []
    for mid in ids:
        task = tasks[mid]
        obs = prior.read_item(task)
        row = read(run.OUT/'records'/(mid+'.json'))
        assert (row['source_group'], row['input'], row['noise']) == (task['source_group_id'], task['input'], refs[mid]['noise'])
        assert set(row['metrics']) == set(plan['prompts'])
        frames.append(len(obs['gt']))
        features = []
        supplemental = {}
        source = kinematics(obs['gt'])
        for tag, caption in plan['prompts'].items():
            view = read(run.OUT/tag/'review'/(mid+'.json'))
            assert (view['mid'],view['caption'],view['metrics']) == (mid,caption,row['metrics'][tag])
            np.testing.assert_allclose(view['gt'], obs['gt'], atol=.000051, rtol=0)
            supplemental[tag] = {}
            for method in run.METHODS:
                path = run.OUT/'features'/mid/(tag+'_'+method+'.npz')
                features.append(artifact(path))
                with np.load(path) as z:
                    assert (str(z['method']),str(z['noise']),str(z['caption'])) == (method,row['noise'],caption)
                    values = z['normalized']*std+mean
                assert values.shape == (len(obs['gt']),263) and np.isfinite(values).all()
                motion = prior.recover_from_ric_torch(torch.from_numpy(values)).numpy()
                np.testing.assert_allclose(view['motions'][method], motion, atol=.000051, rtol=0)
                tilt, counts = diagnostics(motion)
                motion_metrics = kinematics(motion)
                assert counts[1] == motion_metrics['bilateral_peaks']
                supplemental[tag][method] = dict(downward_angle_deg=tilt,
                    repeat_at_6cm=int(counts[0]>=2), repeat_at_12cm=int(counts[2]>=2))
                sensor, _ = prior.measurement(motion,obs,cal)
                rebuilt = dict(sensor, **motion_metrics)
                rebuilt['relative_accel_rmse'] = factorial.study.timing.prior.first.side_difference(motion,obs,cal)
                rebuilt['mean_side_rmse'] = (sensor['left_rmse']+sensor['right_rmse'])/2
                np.testing.assert_allclose([rebuilt[k] for k in run.FIELDS],
                                           [view['metrics'][method][k] for k in run.FIELDS], atol=2e-5, rtol=2e-6)
        assert len({r['sha256'] for r in features}) == 8
        receipts.append(dict(mid=mid, features=[r['sha256'] for r in features]))
        for tag, methods in supplemental.items():
            for method, values in methods.items():
                row['metrics'][tag][method].update(values)
        cache[mid] = source, row['metrics']

    def avg(mid, request, method, field):
        return np.mean([cache[mid][1][form+'_'+request][method][field] for form in ('a','b')])

    groups = {key: [mid for mid in ids if cache[mid][0]['both_repeat']==value]
              for key,value in [('demo_repeats',1),('demo_below_two',0)]}
    out = {}
    for key, group in groups.items():
        result = dict(n=len(group), ids=group)
        if group:
            for req in ('raise','side'):
                result[req] = {}
                for k in ('both_repeat','bilateral_range','torso_wrist_speed','mean_side_rmse'):
                    off = [avg(mid, req, 'off', k) for mid in group]
                    half = [avg(mid, req, 'half', k) for mid in group]
                    result[req][k] = dict(off=float(np.mean(off)),half=float(np.mean(half)),
                        change=factorial.interval(np.subtract(half,off)))
        out[key] = result
    tradeoffs = {}
    for req,field,sign in [('raise','both_repeat',1),('side','torso_wrist_speed',-1)]:
        buckets = {sensor+'_'+text: [] for sensor in ('lower','equal','higher') for text in ('better','tie','worse')}
        for mid in ids:
            sensor_delta = avg(mid, req, 'half', 'mean_side_rmse')-avg(mid, req, 'off', 'mean_side_rmse')
            text_delta = sign*(avg(mid,req,'half',field)-avg(mid,req,'off',field))
            sensor_bucket = 'equal' if sensor_delta == 0 else ('lower' if sensor_delta < 0 else 'higher')
            text_bucket = 'tie' if text_delta == 0 else ('better' if text_delta > 0 else 'worse')
            buckets[sensor_bucket+'_'+text_bucket].append(mid)
        assert sum(map(len,buckets.values())) == len(ids)
        tradeoffs[req] = buckets
    print(len(ids),'sources;',sum(len(r['features']) for r in receipts),'features;',
          {k:v['n'] for k,v in out.items()})
    if partial:
        return
    summary = read(run.OUT/'summary.json')
    for req in ('raise','side'):
        for k in run.FIELDS:
            delta = [avg(mid,req,'half',k)-avg(mid,req,'off',k) for mid in ids]
            direct = factorial.interval(delta)
            reported = summary['imu_effect']['pooled_'+req][k]
            np.testing.assert_allclose([direct['mean'],*direct['ci95']], [reported['mean'],*reported['ci95']],atol=1e-10)
    assert len({tasks[mid]['source_group_id'] for mid in ids})==32
    assert len({tasks[i]['input']['sha256'] for i in ids}) == len(ids)
    geometry = {}
    for req in ('raise','side'):
        geometry[req] = {}
        for field in ('downward_angle_deg','repeat_at_6cm','repeat_at_12cm'):
            off, half = [[avg(mid,req,m,field) for mid in ids] for m in ('off','half')]
            geometry[req][field] = dict(off=float(np.mean(off)),half=float(np.mean(half)),
                                        change=factorial.interval(np.subtract(half,off)))
    compact(run.OUT/'audit.json',dict(n=len(ids), features=sum(len(r['features']) for r in receipts),
            plan=artifact(run.OUT/'plan.json'), summary=artifact(run.OUT/'summary.json'), runner=artifact(Path(__file__)),
            frame_range=[min(frames),max(frames)], geometry='Demo split using the inherited per-wrist height peak rule; exploratory after the first two sources were inspected.',
            strata=out, geometric_sensitivity=geometry, by_source_tradeoffs=tradeoffs, feature_hashes=receipts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true', help='Verify completed sources without writing a report')
    torch.set_num_threads(1)
    audit(parser.parse_args().partial)
