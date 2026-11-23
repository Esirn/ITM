"""Full-validation statistics with explicit source and training-seed denominators."""
import numpy as np


def retrieval_groups(count, seed=20261212):
    if count < 32:
        raise ValueError('At least32 independent sources required')
    rng = np.random.RandomState(seed)
    order = rng.permutation(count).tolist()
    groups = []
    for start in range(0, count, 32):
        queries = order[start:start + 32]
        candidates = list(queries)
        if len(candidates) < 32:
            other = [i for i in order if i not in queries]
            candidates += rng.permutation(other)[:32 - len(candidates)].tolist()
        groups.append(dict(candidates=candidates, query_count=len(queries)))
    return groups


def retrieval_scores(text, motion, groups):
    text, motion = [np.asarray(a, dtype=np.float64) for a in (text, motion)]
    if text.shape != motion.shape or text.ndim != 2 or not all(np.isfinite(a).all() for a in (text, motion)):
        raise ValueError('Finite paired embeddings required')
    ranks = np.zeros(len(text), dtype=np.int64)
    visited = set()
    for group in groups:
        indices = group['candidates']
        n = group['query_count']
        if len(indices) != 32 or len(set(indices)) != 32 or not 0 < n <= 32:
            raise ValueError('Unique32-candidate group required')
        distances = np.linalg.norm(text[indices[:n], None] - motion[indices][None], axis=-1)
        order = np.argsort(distances, axis=1, kind='stable')
        for i, index in enumerate(indices[:n]):
            if index in visited:
                raise ValueError('Repeated query')
            visited.add(index)
            ranks[index] = int(np.flatnonzero(order[i] == i)[0] + 1)
    if visited != set(range(len(text))):
        raise ValueError('Every source must be a query exactly once')
    return np.linalg.norm(text - motion, axis=-1), ranks


def fid_low_rank(real, generated):
    real, generated = [np.asarray(a, dtype=np.float64) for a in (real, generated)]
    if real.shape != generated.shape or real.ndim != 2 or len(real) < 2:
        raise ValueError('Paired equal-size embedding populations required')
    if not all(np.isfinite(a).all() for a in (real, generated)):
        raise ValueError('Finite embeddings required')
    a, b = real - real.mean(0), generated - generated.mean(0)
    denominator = len(a) - 1
    trace_root = np.linalg.svd(a @ b.T / denominator, compute_uv=False).sum()
    score = np.square(real.mean(0) - generated.mean(0)).sum() + (np.square(a).sum() + np.square(b).sum()) / denominator - 2 * trace_root
    if score < -1e-7:
        raise ValueError('Negative FID beyond roundoff')
    return float(max(score, 0))


def metric_mean(rows):
    keys = sorted({key for row in rows for key in row})
    result = {}
    for key in keys:
        values = [row[key] for row in rows if isinstance(row.get(key), (float, int)) and not isinstance(row[key], bool)]
        result[key] = dict(mean=float(np.mean(values)) if values else None, valid_sources=len(values), total_sources=len(rows))
    return result


def seed_aggregate(passes):
    """First average repeats within each trained model; MDM has no training seeds."""
    summary = {}
    for arm in ('MDM', 'absolute', 'delta'):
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
