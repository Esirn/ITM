"""Diagnostics for edited captions; original full-body GT is not the target."""
import numpy as np
from itm.metrics.canonical_b0 import evaluate_motion
from itm.metrics.sensor_relative import evaluate_sensor_relative
from analyze_head_condition_contribution import quality_proxy


def edit_metrics(motion, original_gt):
    original = evaluate_motion(motion, original_gt, 'head')
    result = {k: original[k] for k in ['head_or_wrists_position_joint_proxy_m', 'jerk_absolute_m_s3', 'frames']}
    relative = evaluate_sensor_relative(motion, original_gt, 'head')
    result.update({k: v for k, v in relative.items() if k.startswith('observed_') or k.startswith('GT_observed_')})
    # Original contact frames and original unobserved pose are invalid edited targets.
    q = quality_proxy(motion, np.zeros((len(motion), 4), dtype=bool))
    result.update({k: v for k, v in q.items() if not k.startswith('GT_')})
    p = np.asarray(motion, dtype=np.float64); local = p-p[:, :1]
    left, right = local[:, 20], local[:, 21]
    span = np.linalg.norm(p[:, 16]-p[:, 17], axis=-1)
    if np.any(span <= 1e-6): raise ValueError('Degenerate shoulder span')
    # Continuous geometry descriptors only, without success thresholds.
    result.update(wrist_separation_shoulder_units=float(np.mean(np.linalg.norm(left-right, axis=-1)/span)),
        wrist_separation_SD_shoulder_units=float(np.std(np.linalg.norm(left-right, axis=-1)/span)),
        left_wrist_above_shoulder_m=float(np.mean(p[:, 20, 1]-p[:, 16, 1])),
        right_wrist_above_shoulder_m=float(np.mean(p[:, 21, 1]-p[:, 17, 1])),
        left_wrist_relative_speed_m_s=float(np.linalg.norm(np.diff(left, axis=0)*20, axis=-1).mean()),
        right_wrist_relative_speed_m_s=float(np.linalg.norm(np.diff(right, axis=0)*20, axis=-1).mean()))
    return result


def text_preference(embedding, texts, target):
    values = np.linalg.norm(np.asarray(texts, dtype=np.float64)-np.asarray(embedding, dtype=np.float64), axis=-1)
    if values.shape != (3,) or not np.isfinite(values).all() or target not in range(3): raise ValueError('Three bound captions required')
    return dict(matching_score=float(values[target]), three_caption_target_preferred=float(np.argmin(values) == target),
        three_caption_margin=float(np.min(np.delete(values, target))-values[target]), distances=values.tolist())


def edit_displacement(first, second):
    a, b = [np.asarray(x, dtype=np.float64) for x in (first, second)]
    if a.shape != b.shape or a.ndim != 3 or a.shape[1:] != (22, 3): raise ValueError('Equal full clips required')
    delta = (a-a[:, :1])-(b-b[:, :1])
    rms = lambda x: float(np.sqrt(np.mean(np.sum(x*x, axis=-1))))
    return dict(head_relative_edit_RMS_m=rms(delta[:, [15]]),
        arm_relative_edit_RMS_m=rms(delta[:, [13, 14, 16, 17, 18, 19, 20, 21]]),
        unobserved_relative_edit_RMS_m=rms(delta[:, [j for j in range(22) if j != 15]]))
