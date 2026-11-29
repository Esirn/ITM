"""Compare identical bilateral updates during sampling and after the final output."""
import fcntl
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import run_common_differential_forearms as prior
from itm.models import common_differential_forearm_feedback as bilateral
from itm.models.inertial_sampling_feedback_20261105 import FEEDBACK_STEPS
from run_patent_forearm_overnight import (
    Counter, artifact, assets, co_embeddings, compact, load_evaluator, measurement,
    now, read, read_item, recover_from_ric_torch, verify,
)

OUT = prior.OUT.parent / 'patent-forearm-feedback-timing-20261129-v1'
METHODS = ('paired', 'post1', 'post7', 'during7')


def evaluate(features, mean, std, item, cal):
    motion = recover_from_ric_torch(torch.from_numpy(features * std + mean)).numpy()
    metrics, _ = measurement(motion, item, cal)
    metrics['relative_accel_rmse'] = prior.first.side_difference(motion, item, cal)
    metrics.update(prior.repeat.geometry(motion))
    return motion, metrics


def run():
    start = monotonic()
    torch.set_num_threads(2)
    device = 'cuda:0'
    plans = [read(prior.OUT/str(i)/'plan.json') for i in range(2)]
    ids = plans[0]['ids']
    jobs = sorted(plans[0]['grid'], key=lambda j: (j['training_seed'], j['sampling_seed']))
    pub, base, _, mean, std, _, cal = assets()
    tasks = {r['motion_id']: r for r in pub['examples']}
    assert len({tasks[i]['source_group_id'] for i in ids}) == len(ids) == 157
    assert len(jobs) == len({(j['training_seed'], j['sampling_seed']) for j in jobs}) == 9
    folders = {j['id']: prior.OUT/str(i)/j['id'] for i,p in enumerate(plans) for j in p['jobs']}
    refs = {j['id']: read(verify(j['references'])) for j in jobs}
    cells = {j: read(folder/'cells.json') for j,folder in folders.items()}
    assert all(p['ids'] == ids and p['feedback'] == artifact(Path(bilateral.__file__)) for p in plans)
    plan = dict(parents=[artifact(prior.OUT/str(i)/'plan.json') for i in range(2)],
                cells={j:artifact(folder/'cells.json') for j,folder in folders.items()},
                calibration=base['calibration'], runner=artifact(Path(__file__)),
                methods=list(METHODS), ids=ids, jobs=[j['id'] for j in jobs], steps=list(FEEDBACK_STEPS),
                endpoints=['left_rmse','right_rmse','relative_accel_rmse','jerk','matching'],
                review_job=jobs[0]['id'], review_ids=ids[:32], asymmetry_ids=plans[0]['asymmetric40'])
    if (OUT/'plan.json').exists() and read(OUT/'plan.json') != plan:
        raise ValueError('Existing run has a different protocol')
    compact(OUT/'plan.json', plan)
    means = [mean, std] + [np.load(verify(pub['semantic_assets'][key])).astype(np.float32)
                           for key in ('evaluator_mean','evaluator_std')]
    evaluator, vectorizer = load_evaluator(pub, torch.device('cpu'))
    groups = {j['id']: {} for j in jobs}
    total = len(jobs)*len(ids)
    for index, mid in enumerate(ids):
        task = tasks[mid]
        item = read_item(task)
        feedback = bilateral.CommonDifferentialFeedback(item, cal, mean, std, device)
        for number,job in enumerate(jobs):
            key = job['id']
            receipt = OUT/'records'/key/(mid+'.json')
            record = read(folders[key]/'records'/(mid+'.json'))
            ref = refs[key][mid]
            assert (record['mid'], record['noise'], record['checkpoint'], record['controls']['paired']) == (
                mid, ref['noise'], job['checkpoint'], ref['source'])
            assert tuple(t['step'] for t in record['trace']) == FEEDBACK_STEPS
            if not receipt.exists():
                with np.load(verify(ref['source'])) as z:
                    raw = z['normalized_humanml263'][0,:,0].T.copy()
                feedback.trace.clear()
                state = torch.from_numpy(raw.T.copy())[None,:,None].to(device)
                for attempt in range(1,8):
                    state = feedback(state, 0)
                    if attempt == 1:
                        once = state[0,:,0].T.cpu().numpy().copy()
                seven = state[0,:,0].T.cpu().numpy()
                metrics = {m:cells[key][mid][old] for m,old in [('paired','paired'),('during7','combined')]}
                assert metrics['during7'] == record['metrics']
                arms = {'post1':once, 'post7':seven}
                review = number == 0 and mid in plan['review_ids']
                # Recheck archived comparators before summarizing, and decode all preview cases.
                if index == 0 or review:
                    with np.load(verify(record['source'])) as z:
                        arms.update(paired=raw, during7=z['normalized'].copy())
                te, me = co_embeddings(evaluator, vectorizer, [task]*len(arms), list(arms.values()), means, Counter())
                motions = {}
                for (arm,features),matching in zip(arms.items(), np.linalg.norm(te-me, axis=1)):
                    motion, values = evaluate(features, mean, std, item, cal)
                    values['matching'] = float(matching)
                    if arm in metrics:
                        for field in prior.first.FIELDS:
                            np.testing.assert_allclose(values[field], metrics[arm][field], atol=2e-4, rtol=1e-5)
                    else:
                        metrics[arm] = values
                    if review:
                        motions[arm] = motion.round(4).tolist()
                if review:
                    compact(OUT/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],gt=item['gt'].round(4).tolist(),
                            motions=motions, metrics=metrics))
                compact(receipt,dict(mid=mid,job=key,noise=ref['noise'],input=task['input'],paired=ref['source'],
                                     during7=record['source'],metrics=metrics,post_trace=feedback.trace))
            groups[key][mid] = read(receipt)['metrics']
        done = (index+1)*len(jobs)
        eta = round((monotonic()-start)*(total-done)/done)
        compact(OUT/'progress.json',dict(done=done,total=total,eta_seconds=eta,updated=now().isoformat(),mid=mid))
        print(f'{done}/{total} paired cells · {mid} · ETA {eta}s',flush=True)
    reports = {}
    for label,subset in [('all157',ids),('asymmetric40',plan['asymmetry_ids'])]:
        result = prior.first.summarize(list(groups.values()),subset,METHODS)
        result['weight_draw_cells'] = result.pop('weights')
        geometry = {}
        for field in prior.repeat.QUALITY:
            keep = [i for i in subset if all(g[i][m][field] is not None for g in groups.values() for m in METHODS)]
            geometry[field] = dict(n=len(keep), means={m:float(np.mean([g[i][m][field] for g in groups.values()
                                    for i in keep])) for m in METHODS} if keep else {})
        result['geometry'] = geometry
        reports[label] = result
    compact(OUT/'summary.json',reports)


if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with open(OUT/'worker.lock','a') as lock, torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
