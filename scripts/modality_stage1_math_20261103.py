"""Diagnostic operators; no learned arbitration or new physical accuracy metric."""
import numpy as np

FLAG_RULES = dict(control_margin_m=.01, matching_margin=.25,
                  activity_ratio=.5, minimum_GT_head_speed_m_s=.1,
                  jerk_ratio=1.5, minimum_GT_jerk_m_s3=5., penetration_m=.005)


def second_difference_matrix(frames, fps):
    d = np.zeros((frames - 2, frames), dtype=np.float64)
    for i in range(frames - 2):
        d[i, i:i+3] = [fps**2, -2*fps**2, fps**2]
    return d


def mount_points(joint, orientation, lever):
    return np.asarray(joint, dtype=np.float64) + np.einsum(
        'tij,j->ti', np.asarray(orientation, dtype=np.float64), np.asarray(lever, dtype=np.float64))


def vector_rms(values):
    v = np.asarray(values, dtype=np.float64)
    assert v.ndim == 2 and v.shape[1] == 3 and len(v) and np.isfinite(v).all()
    return float(np.sqrt(np.square(v).sum(-1).mean()))


def source_summary(rows):
    result = {}
    for mid in sorted({r['motion_id'] for r in rows}):
        selected = [r for r in rows if r['motion_id'] == mid]
        arms = {}
        for arm in ['MDM', 'controlnet']:
            rr = [r for r in selected if r['arm'] == arm]
            assert rr
            arms[arm] = {k:float(np.mean([r['metrics'][k] for r in rr]))
                         for k,v in rr[0]['metrics'].items() if isinstance(v,(int,float))}
        a,b = arms['controlnet'],arms['MDM']; f=FLAG_RULES
        control_delta=a['observed_relative_position_mean_m']-b['observed_relative_position_mean_m']
        matching_delta=a['matching_score']-b['matching_score']
        gt_speed=a['GT_observed_relative_speed_RMS_m_s']
        ratio=a['observed_relative_speed_RMS_m_s']/max(gt_speed,1e-12)
        flags=dict(local_pair_error_worse=control_delta>f['control_margin_m'],
            matching_worse=matching_delta>f['matching_margin'],
            control_matching_tradeoff=control_delta < -f['control_margin_m'] and matching_delta>f['matching_margin'],
            reduced_head_activity=gt_speed>=f['minimum_GT_head_speed_m_s'] and ratio<f['activity_ratio'],
            high_jerk_proxy=a['GT_jerk_absolute_m_s3']>=f['minimum_GT_jerk_m_s3'] and a['jerk_absolute_m_s3']>f['jerk_ratio']*a['GT_jerk_absolute_m_s3'],
            penetration_proxy=a['floor_penetration_mean_proxy_m']>f['penetration_m'])
        result[mid]=dict(motion_id=mid,metrics=arms,flags=flags,control_delta_m=control_delta,
                         matching_delta=matching_delta,head_speed_ratio=ratio,
                         human_review='unreviewed',relation='unclassified')
    return result
