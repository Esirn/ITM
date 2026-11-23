"""Validate a calibrated single head stream and independent orientation references."""
import numpy as np
from scipy.spatial.transform import Rotation

def rotation_series(value):
    a=np.asarray(value,float)
    if a.ndim!=3 or a.shape[1:]!=(3,3) or not np.isfinite(a).all():
        raise ValueError('Expected finite T by 3 by 3 matrices')
    if not np.allclose(a.transpose(0,2,1)@a,np.eye(3),atol=1e-4) or not np.allclose(np.linalg.det(a),1.,atol=1e-4):
        raise ValueError('Rotations must be right-handed and orthonormal')
    return Rotation.from_matrix(a)

def check_stream(data):
    t=np.asarray(data['time_s'],float)
    a=np.asarray(data['world_linear_acceleration_m_s2'],float)
    r=rotation_series(data['segment_to_world'])
    if t.ndim!=1 or len(t)<2 or a.shape!=(len(t),3) or len(r)!=len(t) or not np.isfinite(a).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Invalid stream dimensions or timestamps')
    return dict(frames=len(t),median_hz=1/np.median(np.diff(t)),max_gap_seconds=np.diff(t).max())

def orientation_errors(predicted,reference,time_s):
    p,r=map(rotation_series,(predicted,reference))
    t=np.asarray(time_s,float)
    if t.ndim!=1 or len(p)!=len(r) or len(t)!=len(r) or len(t)<2 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Aligned time support required')
    omega=lambda a:(a[1:]*a[:-1].inv()).as_rotvec()/np.diff(t)[:,None]
    return dict(orientation_mean_deg=np.degrees((p.inv()*r).magnitude()).mean(),angular_velocity_rmse_rad_s=np.sqrt(np.mean(np.sum((omega(p)-omega(r))**2,axis=1))))
