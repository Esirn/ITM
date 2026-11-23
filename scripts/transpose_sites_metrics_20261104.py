"""Fixed six-site diagnostics, with explicit conditioning on observed rotations."""
import numpy as np
from itm.data.transpose_placement import NAMES,ROTATION_JOINTS,CONFIGS
from imu_observation_metrics_20261103_v3 import reconstruct_acceleration,acceleration_metrics,PRIMARY_OPERATOR
from publication_robustness import motion_metrics


def metrics_for(motion,item,mean,std,calibration,config):
    m=np.asarray(motion);metrics=motion_metrics(m,item,mean,std);curves={};positions=[]
    for slot,(name,joint) in enumerate(zip(NAMES,ROTATION_JOINTS)):
        r=item['orientation'][:,slot];lever=np.asarray(calibration['lever_m'][slot]);p=m[:,joint]+np.einsum('tij,j->ti',r,lever);positions.append(p)
        a,valid=reconstruct_acceleration(m[:,joint],r,item['timestamps'],lever,PRIMARY_OPERATOR)
        values,error=acceleration_metrics(a,item['acceleration'][:,slot],valid,[calibration['thresholds_m_s2'][slot]])
        for key in ['RMSE_m_s2','P95_error_m_s2','mean_error_m_s2','evaluation_coverage']:
            metrics[name+'_acceleration_'+key]=values[key]
        metrics[name+'_acceleration_frame_failure_fraction']=values['curve'][0]['frame_failure_fraction']
        metrics[name+'_acceleration_clip_failure_P95']=values['curve'][0]['clip_failure_P95']
        metrics[name+'_joint_position_proxy_m']=float(np.linalg.norm(m[:,joint]-item['gt'][:,joint],axis=-1).mean())
        curves[name]=dict(predicted_acceleration=a.tolist(),error=error.tolist(),valid=valid.tolist())
    metrics['six_site_acceleration_RMSE_mean_m_s2']=float(np.mean([metrics[n+'_acceleration_RMSE_m_s2'] for n in NAMES]))
    metrics['active_sites_conditional_acceleration_P95_clip_failure']=max(metrics[NAMES[i]+'_acceleration_clip_failure_P95'] for i in CONFIGS[config])
    # All methods retain the same six-site and per-site columns. Active-site
    # aggregates describe only that configuration; their denominators differ.
    return metrics,curves,np.stack(positions,axis=1)
