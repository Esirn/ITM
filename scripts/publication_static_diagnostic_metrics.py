"""Signal interventions and kinematic descriptors without counterfactual GT errors."""
import numpy as np
from analyze_head_condition_contribution import quality_proxy

VARIANTS = ('observed', 'physical_static', 'zero_acc_orientation', 'missing')


def signal(item, variant):
    if variant not in VARIANTS: raise ValueError(variant)
    value = item['imu'].copy()
    if variant == 'physical_static': value = item['reference'].copy()
    if variant == 'zero_acc_orientation': value[:, :, :3] = item['reference'][:, :, :3]
    result = dict(item, imu=value, sensor_mask=np.array([False, False, False, False, variant != 'missing', False]),
                  motion=np.zeros((len(value), 263), np.float32))
    return result


def motion_metrics(motion):
    p = np.asarray(motion, dtype=np.float64)
    if p.ndim != 3 or p.shape[1:] != (22, 3) or len(p) < 4 or not np.isfinite(p).all():
        raise ValueError('Complete finite motion required')
    relative = p-p[:, :1]
    rms = lambda x: float(np.sqrt(np.mean(np.sum(x*x, axis=-1))))
    result = {}
    for name, value in [('head_world', p[:, [15]]), ('head_relative', relative[:, [15]]),
                        ('unobserved_relative', relative[:, [j for j in range(22) if j != 15]]), ('root_world', p[:, [0]])]:
        result[name+'_spread_RMS_m'] = rms(value-value.mean(axis=0, keepdims=True))
        result[name+'_speed_RMS_m_s'] = rms(np.diff(value, axis=0)*20)
    quality = quality_proxy(p, np.zeros((len(p), 4), dtype=bool))
    result['jerk_absolute_m_s3'] = float(np.linalg.norm(np.diff(p, n=3, axis=0)*20**3, axis=-1).mean())
    for key in ['floor_penetration_mean_proxy_m', 'foot_below_floor_5mm_fraction_proxy']:
        result[key] = quality[key]
    return result


def displacement(first, second):
    a,b = (np.asarray(v, dtype=np.float64) for v in (first,second))
    if a.shape != b.shape or a.ndim != 3 or a.shape[1:] != (22,3): raise ValueError('Paired complete shapes required')
    rms=lambda x: float(np.sqrt(np.mean(np.sum(x*x,axis=-1))))
    local=(a-a[:,:1])-(b-b[:,:1])
    return dict(head_relative_response_RMS_m=rms(local[:,[15]]),
                unobserved_relative_response_RMS_m=rms(local[:,[j for j in range(22) if j!=15]]),
                head_world_response_RMS_m=rms((a-b)[:,[15]]))


def uniform_translation(motion, timestamps, velocity=(.5,0.,0.)):
    p=np.asarray(motion,dtype=np.float64);t=np.asarray(timestamps,dtype=np.float64)
    # Recovered timestamps are float32; use their audited physical 20Hz grid.
    np.testing.assert_allclose(t,np.arange(len(p))/20,atol=1e-6,rtol=0)
    translation=np.arange(len(p),dtype=np.float64)[:,None,None]/20*np.asarray(velocity)[None,None,:]
    moved=p+translation
    error=float(np.max(np.abs(np.diff(moved,n=2,axis=0)-np.diff(p,n=2,axis=0)))*400)
    if error>1e-9: raise ValueError('Uniform-velocity acceleration invariance failed')
    return moved,dict(velocity_m_s=list(velocity),finite_difference_acceleration_max_error_m_s2=error,
                      final_translation_m=translation[-1,0].tolist(),orientation_unchanged=True,
                      supplied_IMU_unchanged=True,additional_model_calls=0,
                      interpretation='Analytic Galilean ambiguity; transformed original motion is a compatible reference, not a second generated output or sensor-mount recovery.')
