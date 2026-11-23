"""Replicate the single-step correction comparison on archived predictions, on CPU."""
import numpy as np
import torch

from run_patent_feedback_replication import (
    BASE, DRAW, HISTORY, OUT, PREVIOUS, SEEDS, artifact, compact, controller, load_data, read, verify,
)


def compare(head, item, mean, std, cal):
    settings = dict(timestamps=item['timestamps'], orientation=item['orientation'][:, 4],
                    acceleration=item['acceleration'][:, 4], lever=cal['lever_m'][4],
                    mean=mean, std=std, device='cpu', relative_damping=.001)
    raw = controller('m1', settings)
    smooth = controller('smooth', settings)
    residual = raw.a @ head + raw.b - raw.observed
    p95 = float(torch.quantile(residual.norm(dim=-1), .95))
    row = dict(active=p95 > cal['thresholds_m_s2'][4], initial_p95=p95, matched=False)
    if not row['active']:
        return row

    def displacement(control):
        d = -.25 * (control.lift @ residual)
        d = d - d[:1]
        return d * min(1., .05 / max(float(d.norm(dim=-1).max()), 1e-12))

    def rmse(r):
        return float(r.square().sum(-1).mean().sqrt())

    base = displacement(raw)
    regularized = displacement(smooth)
    effect = raw.a @ base
    goal = rmse(residual + raw.a @ regularized)
    if not rmse(residual + effect) <= goal <= rmse(residual):
        return row
    low, high = 0., 1.
    for _ in range(45):
        mid = (low + high) / 2.
        if rmse(residual + mid * effect) > goal:
            low = mid
        else:
            high = mid
    base *= (low + high) / 2.
    def jerk(d):
        return float(torch.diff(d, n=3, dim=0).norm(dim=-1).mean() * 20**3)
    mismatch = abs(rmse(residual + raw.a @ base) - goal)
    assert mismatch < 1e-7
    return dict(row, matched=True, RMSE=goal, absolute_mismatch=mismatch,
                base_displacement_jerk=jerk(base), smooth_displacement_jerk=jerk(regularized))


def summarize(rows):
    matched = [r for r in rows if r['matched']]
    base = [r['base_displacement_jerk'] for r in matched]
    smooth = [r['smooth_displacement_jerk'] for r in matched]
    return dict(total=len(rows), triggered=sum(r['active'] for r in rows), matched=len(matched),
                reduced=sum(a < b for a,b in zip(smooth,base)),
                mean_base_jerk=float(np.mean(base)) if base else None,
                mean_smooth_jerk=float(np.mean(smooth)) if smooth else None)


if __name__ == '__main__':
    torch.set_num_threads(1)
    plan = read(BASE)
    data, mean, std, cal = load_data(plan)
    reference = read(PREVIOUS/'matched_single_step.json')['rows']
    by_id = {r['mid']: r for r in reference}
    records = []
    stats = {}
    for seed in SEEDS:
        passed = read(HISTORY/f'full-m1-{seed}-{DRAW}'/'passes/strong.json')['rows']
        assert len({r['motion_id'] for r in passed}) == len(passed) == 157
        rows = []
        for hist in passed:
            mid = hist['motion_id']
            assert hist['checkpoint'] == plan['model_by_seed'][str(seed)]['checkpoint']
            assert hist['random_plan_id'] == plan['noise_ids'][f'{seed}-{DRAW}'][mid]
            with np.load(verify(hist['source'])) as z:
                head = torch.from_numpy(z['motion'][0,:,15]).double()
            row = dict(compare(head, data[mid], mean, std, cal), mid=mid, seed=seed)
            if seed == SEEDS[0] and mid in by_id:
                old = by_id[mid]
                assert old['active'] == row['active']
                if row['active']:
                    for k in ('base_displacement_jerk','smooth_displacement_jerk','RMSE'):
                        np.testing.assert_allclose(row[k],old[k],rtol=1e-8,atol=1e-8)
            rows.append(row)
        stats[str(seed)] = {k:summarize(subset) for k,subset in (
            ('all157',rows),('original8',[r for r in rows if r['mid'] in by_id]),
            ('additional24',[r for r in rows if r['mid'] in plan['main_ids'][8:]]))}
        records.extend(rows)
        print(seed, stats[str(seed)], flush=True)
    compact(OUT/'matched_single_step_157.json',dict(
        scope='One correction on each saved strong prediction. Matched residual, correction-displacement jerk only.',
        script=artifact(__file__), sampling_seed=DRAW, summary=stats, rows=records))
