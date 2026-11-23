"""Official head-only RNN adapter; pose only, without root translation."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
import torch
from itm.metrics.sensor_relative import evaluate_sensor_relative


def load_official(snapshot,body_asset,device='cpu'):
    from build_standard_imu_cache import _enable_legacy_chumpy_compatibility
    _enable_legacy_chumpy_compatibility()
    snapshot=Path(snapshot).resolve();sys.path.insert(0,str(snapshot))
    import imuposer
    from imuposer import math
    from imuposer.smpl.parametricModel import ParametricModel
    assert Path(imuposer.__file__).resolve().is_relative_to(snapshot)
    spec=importlib.util.spec_from_file_location('publication_official_imuposer_rnn',snapshot/'imuposer/models/LSTMs/RNN.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.RNN,math,ParametricModel(str(body_asset),device=torch.device(device))


def head_features(acceleration,orientation):
    a=np.asarray(acceleration,dtype=np.float32);r=np.asarray(orientation,dtype=np.float32)
    assert a.shape==(len(a),6,3) and r.shape==(len(a),6,3,3)
    return np.concatenate((a[:,4]/30.,r[:,4].reshape(len(a),9)),axis=-1)


def masked_pose_loss(prediction,target,target_joints,lengths,math,body,per_clip=False):
    """Official6D MSE + mean-shape24-joint FK MSE, equal per complete clip."""
    b,t,d=prediction.shape
    assert d==144 and target.shape==prediction.shape and target_joints.shape==(b,t,24,3)
    lengths=lengths.to(prediction.device);mask=torch.arange(t,device=prediction.device)[None]<lengths[:,None]
    p=prediction[mask];g=target[mask]
    rotation=math.r6d_to_rotation_matrix(p).view(-1,24,3,3)
    joints=body.forward_kinematics(rotation)[1]
    pose=torch.zeros((b,t),device=p.device).masked_scatter(mask,(p-g).square().mean(-1)).sum(1)/lengths.float()
    joint=torch.zeros((b,t),device=p.device).masked_scatter(mask,(joints-target_joints[mask]).square().mean((-1,-2))).sum(1)/lengths.float()
    if not per_clip:pose,joint=pose.mean(),joint.mean()
    return pose+joint,pose,joint


def pose_metrics(prediction,target,rotation=None,target_rotation=None):
    """Never generate world/root/semantic scores from root-anchored poses."""
    p,g=(np.asarray(x,dtype=np.float64) for x in (prediction,target))
    p=p-p[:,:1];g=g-g[:,:1]
    values=evaluate_sensor_relative(p,g,'head')
    result={k:v for k,v in values.items() if k.startswith(('observed_relative_','GT_observed_relative_'))}
    e=p-g
    result.update(root_relative_MPJPE_m=float(np.linalg.norm(e,axis=-1).mean()),
        root_relative_velocity_RMSE_m_s=float(np.sqrt(np.square(np.diff(e,axis=0)*20).sum(-1).mean())),
        root_relative_jerk_mean_m_s3=float(np.linalg.norm(np.diff(p,n=3,axis=0)*20**3,axis=-1).mean()))
    if rotation is not None:
        r,s=(np.asarray(x,dtype=np.float64) for x in (rotation,target_rotation))
        relative=np.swapaxes(r,-1,-2)@s
        cosine=np.clip((np.trace(relative,axis1=-2,axis2=-1)-1)/2,-1,1)
        result['local_rotation_mean_error_deg']=float(np.rad2deg(np.arccos(cosine)).mean())
    for key in ['global_MPJPE_m','head_or_wrists_position_joint_proxy_m','root_path_RMSE_m','matching_score',
        'R_precision_top1_32candidate','FID_fullbody','Diversity_150pairs','GT_contact_horizontal_speed_proxy_m_s','floor_penetration_mean_proxy_m']:
        result[key]=None
    return result
