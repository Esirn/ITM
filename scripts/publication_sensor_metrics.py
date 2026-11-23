"""Fixed joint metrics across head/wrists input configurations."""
import numpy as np
from itm.metrics.canonical_b0 import evaluate_motion
from itm.metrics.sensor_relative import evaluate_sensor_relative

SLOTS={'head':[4],'wrists':[0,1],'head_wrists':[0,1,4]}


def with_sensor_config(item,config):
    if config not in SLOTS:raise ValueError('Unknown sensor configuration')
    mask=np.zeros(6,dtype=bool);mask[SLOTS[config]]=True
    return dict(item,sensor_mask=mask)


def sensor_metrics(motion,gt):
    # Same head and bilateral-wrist columns for every model, not changing denominators.
    result=evaluate_motion(motion,gt,'head')
    result.update(evaluate_sensor_relative(motion,gt,'head'))
    for config in ['head','wrists']:
        result.update({config+'_'+k:v for k,v in evaluate_sensor_relative(motion,gt,config).items()})
        result[config+'_world_position_mean_m']=evaluate_motion(motion,gt,config)['head_or_wrists_position_joint_proxy_m']
    return {k:v for k,v in result.items() if isinstance(v,(float,int)) and not isinstance(v,bool)}


def load_sensor_model(package,state,device,config):
    from mdm_ric_only_runtime import load_ric_model
    if config not in ('wrists','head_wrists'):raise ValueError('New model must be wrists or head+wrists')
    if state.get('checkpoint_schema'):
        assert state['checkpoint_schema']=='publication-sensor-config-v1'
        assert state['sensor_config']==config and state['sensor_slots']==SLOTS[config]
    assert state['control_config']['reference_mode']=='none'
    return load_ric_model(package,state,device)
