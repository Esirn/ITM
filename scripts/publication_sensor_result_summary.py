"""Aggregate every explicitly declared sensor configuration, preserving seed nesting."""
import numpy as np

ARMS = ('MDM', 'head', 'wrists', 'head_wrists')


def aggregate(passes):
    if {p['arm'] for p in passes} != set(ARMS):
        raise ValueError('All four declared comparison methods are required')
    result = {}
    for arm in ARMS:
        selected = [p for p in passes if p['arm'] == arm]
        grouped = {}
        for p in selected:
            grouped.setdefault(p['training_seed'], []).append(p)
        expected = {None} if arm == 'MDM' else {20261012, 20261013, 20261014}
        if set(grouped) != expected or any(sorted(p['sampling_seed'] for p in g) != [20261112, 20261113, 20261114] for g in grouped.values()):
            raise ValueError('Missing or duplicate seed/repeat')
        output = {}
        for key in sorted({k for p in selected for k in p['metrics']}):
            seeds = []
            for seed, group in sorted(grouped.items(), key=lambda v: v[0] or 0):
                values = [p['metrics'][key]['mean'] for p in group if p['metrics'][key]['mean'] is not None]
                if values:
                    seeds.append(dict(training_seed=seed, sampling_repeats=len(values), mean=float(np.mean(values)),
                                      sampling_repeat_std=float(np.std(values, ddof=1)) if len(values) > 1 else None))
            values = [v['mean'] for v in seeds]
            output[key] = dict(mean=float(np.mean(values)) if values else None,
                training_seed_std=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                valid_training_seeds=len(values) if arm != 'MDM' else 0, sampling_repeats=len(selected), per_seed=seeds)
        result[arm] = output
    return result
