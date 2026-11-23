"""Versioned TransPose sensor placement; legacy thigh caches remain unchanged.

Only placement follows TransPose. ITM keeps world linear acceleration, the
existing 30Hz difference/smooth5 operator and the physical 20Hz time bridge.
It does not adopt pelvis-relative preprocessing or TransPose's 60Hz operator.
"""
import numpy as np
from itm.data.standard_imu import moving_average,second_difference

PLACEMENT_VERSION='transpose-six-sites-itm-20261104-v1'
NAMES=('left_forearm','right_forearm','left_lower_leg','right_lower_leg','head','pelvis')
VERTICES=(1961,5424,1176,4662,411,3021)
ROTATION_JOINTS=(18,19,4,5,15,0)
CONFIGS={'head':[4],'head_forearms':[0,1,4],'head_lowerlegs':[2,3,4],
         'head_pelvis':[4,5],'head_forearms_lowerlegs':[0,1,2,3,4],
         'six':[0,1,2,3,4,5]}
UNCHANGED_SLOTS=(0,1,4,5)


def mask_for(config):
    if config not in CONFIGS:raise ValueError('Unknown placement configuration: '+str(config))
    mask=np.zeros(6,dtype=bool);mask[CONFIGS[config]]=True
    return mask


def configured(item,config,inference=False):
    result=dict(item,sensor_mask=mask_for(config))
    if inference:
        result={k:result[k] for k in ['imu','reference','timestamps','text','sensor_mask']}
        result['motion']=np.zeros((len(result['imu']),263),dtype=np.float32)
    return result


def synthesize(vertices,global_rotation,fps=30.):
    v,r=np.asarray(vertices,dtype=np.float32),np.asarray(global_rotation,dtype=np.float32)
    if v.ndim!=3 or v.shape[1:]!=(6890,3) or r.shape!=(len(v),24,3,3):raise ValueError('Complete SMPL6890 mesh and24 global rotations required')
    if not np.isfinite(v).all() or not np.isfinite(r).all():raise ValueError('Nonfinite source')
    p=v[:,VERTICES].copy()
    return moving_average(second_difference(p,fps=fps),5),r[:,ROTATION_JOINTS].copy(),p
