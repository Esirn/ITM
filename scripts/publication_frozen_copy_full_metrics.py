"""Seed/repeat aggregation for the same-MDM strong-baseline comparison."""
import numpy as np
from publication_head_full_metrics import retrieval_groups, retrieval_scores, fid_low_rank, metric_mean

def seed_aggregate(passes):
    """First average repeats within each trained model; MDM has no training seeds."""
    summary = {}
    for arm in ('MDM', 'absolute', 'controlnet', 'frozen_copy'):
        rows = [p for p in passes if p['arm'] == arm]
        if not rows:
            continue
        metrics = sorted({key for p in rows for key in p['metrics']})
        grouped = {}
        for p in rows:
            grouped.setdefault(str(p['training_seed']), []).append(p)
        output = {}
        for key in metrics:
            per_seed = []
            for seed, group in grouped.items():
                values = [p['metrics'][key]['mean'] for p in group if p['metrics'][key]['mean'] is not None]
                if values:
                    per_seed.append(dict(training_seed=None if seed == 'None' else int(seed), sampling_repeats=len(values),
                        mean=float(np.mean(values)), sampling_repeat_std=float(np.std(values, ddof=1)) if len(values) > 1 else None))
            values = [r['mean'] for r in per_seed]
            output[key] = dict(mean=float(np.mean(values)) if values else None,
                training_seed_std=float(np.std(values, ddof=1)) if len(values) > 1 and arm != 'MDM' else None,
                valid_training_seeds=len(values) if arm != 'MDM' else 0,
                sampling_repeats=len(rows), per_seed=per_seed)
        summary[arm] = output
    return summary
