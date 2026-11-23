"""Fixed overnight matrix and actual-input observation diagnostics."""
import numpy as np
from imu_observation_metrics_20261103_v3 import reconstruct_acceleration,acceleration_metrics,PRIMARY_OPERATOR

SEEDS=(20261012,20261013,20261014)
DRAWS=(20261112,20261113,20261114)
CONDITIONS=('conditional_text_cfg','imu_only','mismatched')


def jobs(models):
    result=[]
    def add(condition,seed,draw,optional=False):
        m=next(m for m in models if m['training_seed']==seed)
        result.append(dict(id=f'{condition}-{seed}-{draw}',condition=condition,training_seed=seed,sampling_seed=draw,
            checkpoint=m['checkpoint'],sources=103 if condition=='mismatched' else 157,optional=optional))
    for draw in DRAWS:
        for seed in SEEDS:add('conditional_text_cfg',seed,draw)
    for draw in DRAWS[:2]:
        for seed in SEEDS:
            for condition in ['imu_only','mismatched']:add(condition,seed,draw)
    for seed in SEEDS:
        for condition in ['imu_only','mismatched']:add(condition,seed,DRAWS[2],True)
    return result


def conditioning_item(item,condition,donor=None):
    if condition not in ('paired','conditional_text_cfg','imu_only','mismatched','imu_off'):raise ValueError(condition)
    imu=item['imu'].copy()
    if condition=='mismatched':
        if donor is None or len(donor['imu'])!=len(imu):raise ValueError('Same-duration donor required')
        np.testing.assert_array_equal(item['timestamps'],donor['timestamps'])
        imu[:,4]=donor['imu'][:,4]
    return dict(imu=imu,reference=item['reference'],timestamps=item['timestamps'],text=item['text'],
        motion=np.zeros((len(imu),263),np.float32),sensor_mask=np.array([False,False,False,False,True,False]))


def observation(motion,item,lever,tau):
    a,valid=reconstruct_acceleration(np.asarray(motion)[:,15],item['orientation'][:,4],item['timestamps'],lever,PRIMARY_OPERATOR)
    metrics,error=acceleration_metrics(a,item['acceleration'][:,4],valid,[tau])
    return dict(RMSE_m_s2=metrics['RMSE_m_s2'],mean_error_m_s2=metrics['mean_error_m_s2'],
        P95_error_m_s2=metrics['P95_error_m_s2'],frame_failure_fraction=metrics['curve'][0]['frame_failure_fraction'],
        clip_failure_P95=metrics['curve'][0]['clip_failure_P95'],evaluation_coverage=metrics['evaluation_coverage']),a,error,valid


def apply_head_orientation(local_rotation,global_rotation,observed,head=15,parent=12):
    result=np.asarray(local_rotation).copy()
    result[:,head]=np.asarray(global_rotation)[:,parent].swapaxes(-1,-2)@np.asarray(observed)
    return result


def admission_seconds(samples,seconds_per_sample):
    # A resource gate, never a selection on method performance.
    return float(samples*max(9.,seconds_per_sample*1.2)+120.)
