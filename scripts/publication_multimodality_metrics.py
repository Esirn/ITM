"""Condition-level diversity and stability; no cropped standard FID."""
import itertools
import numpy as np

PAIRS = list(itertools.combinations(range(10), 2))


def pairwise_embedding_distance(embedding):
    value = np.asarray(embedding, dtype=np.float64)
    if value.ndim != 2 or len(value) < 2 or not np.isfinite(value).all():
        raise ValueError('At least two finite motion embeddings required')
    return float(np.mean([np.linalg.norm(value[a]-value[b])
                          for a, b in itertools.combinations(range(len(value)), 2)]))


def joint_variation(motions):
    """Mean pointwise RMS spread, after per-frame root translation removal.

    Single-head observed joint15; other21 joints are diagnostic proxies.
    Root translation is reported separately and never added from GT.
    """
    value = np.asarray(motions, dtype=np.float64)
    if value.ndim != 4 or value.shape[2:] != (22, 3) or not np.isfinite(value).all():
        raise ValueError('Expected K,T,22,3 finite world joints')
    relative = value-value[:, :, :1]
    def spread(points):
        return float(np.sqrt(np.mean(np.sum((points-points.mean(axis=0))**2, axis=-1))))
    return dict(head_relative_spread_RMS_m=spread(relative[:, :, [15]]),
                unobserved_relative_spread_RMS_m=spread(relative[:, :, [j for j in range(22) if j != 15]]),
                root_translation_spread_RMS_m=spread(value[:, :, :1]))


def condition_metrics(rows, official_pairs):
    if len(rows) < 2: raise ValueError('Two or more repeats required')
    values = dict(conditional_MM_all_distinct_pairs=pairwise_embedding_distance([r['embedding'] for r in rows]),
                  repeats=len(rows), distinct_pairs=len(rows)*(len(rows)-1)//2, formal=len(rows) == 10)
    for key in ['observed_relative_position_mean_m', 'observed_relative_velocity_RMSE_m_s',
                'head_or_wrists_position_joint_proxy_m', 'root_relative_MPJPE_m', 'root_path_RMSE_m',
                'matching_score', 'observed_relative_jerk_mean_m_s3', 'jerk_absolute_m_s3',
                'GT_contact_horizontal_speed_proxy_m_s', 'GT_contact_coverage', 'floor_penetration_mean_proxy_m']:
        array = np.array([r['metrics'][key] for r in rows if r['metrics'].get(key) is not None], dtype=np.float64)
        values[key] = float(array.mean()) if len(array) else None
        values[key+'_repeat_std'] = float(array.std(ddof=1)) if len(array) > 1 else None
    if len(rows) == 10:
        array = np.asarray([r['embedding'] for r in rows], dtype=np.float64)
        values['conditional_MM_official_9pairs'] = float(np.mean([np.linalg.norm(array[a]-array[b]) for a, b in official_pairs]))
    return values


def bootstrap_means(values, seed=20261019, repeats=2000):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all(): raise ValueError('Finite source means required')
    rng = np.random.default_rng(seed)
    means = array[rng.integers(0, len(array), size=(repeats, len(array)))].mean(axis=1)
    return [float(x) for x in np.quantile(means, [.025, .975])]
