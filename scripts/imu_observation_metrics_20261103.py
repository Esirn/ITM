"""Conditional head-translation acceleration diagnostics, not full IMU closure."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation,Slerp

OPERATORS=('native20','sensor_linear30','sensor_cubic30','joint_cubic_slerp30')
PRIMARY_OPERATOR='joint_cubic_slerp30'
THRESHOLDS_M_S2=(.1,.2,.5,1.,2.,5.,10.)


def _acceleration(points,fps):
    p=np.asarray(points,dtype=np.float64);a=np.zeros_like(p)
    a[1:-1]=(p[:-2]+p[2:]-2*p[1:-1])*fps**2
    padded=np.pad(a,((2,2),(0,0)),mode='edge')
    return np.stack([padded[i:i+5].mean(0) for i in range(len(p))])


def reconstruct_acceleration(head_position,observed_orientation,timestamps,lever,operator,
                             frame_mask=None):
    """Uses T generated positions + T observed rotations, no GT pose or terminal frame.

    Rotations are side information for mount translation. They are NOT predicted
    orientations and MUST NOT be scored as the model's orientation accuracy.
    """
    if operator not in OPERATORS:raise ValueError(operator)
    p,r,t,lever=[np.asarray(v,dtype=np.float64) for v in (head_position,observed_orientation,timestamps,lever)]
    if p.shape!=(len(t),3) or r.shape!=(len(t),3,3) or lever.shape!=(3,) or len(t)<7:
        raise ValueError('Complete T>=7 head positions, rotations, times and fixed lever required')
    if not all(np.isfinite(v).all() for v in (p,r,t,lever)):raise ValueError('Nonfinite observation')
    if frame_mask is not None and not np.asarray(frame_mask,dtype=bool).all():
        raise NotImplementedError('Missing-frame operator requires separate support/calibration')
    np.testing.assert_allclose(np.diff(t),.05,atol=1e-7,rtol=0)
    np.testing.assert_allclose(r@r.swapaxes(-1,-2),np.broadcast_to(np.eye(3),r.shape),atol=2e-5,rtol=0)
    np.testing.assert_allclose(np.linalg.det(r),1.,atol=2e-5,rtol=0)
    t=t-t[0];sensor=p+np.einsum('tij,j->ti',r,lever)
    if operator=='native20':result=_acceleration(sensor,20.)
    else:
        time30=np.arange(int(np.ceil(t[-1]*30-1e-9))+1,dtype=np.float64)/30
        inside=np.clip(time30,t[0],t[-1])
        if operator=='sensor_linear30':positions=np.column_stack([np.interp(inside,t,sensor[:,k]) for k in range(3)])
        elif operator=='sensor_cubic30':positions=CubicSpline(t,sensor,axis=0,bc_type='natural')(inside)
        else:
            joints=CubicSpline(t,p,axis=0,bc_type='natural')(inside)
            rotations=Slerp(t,Rotation.from_matrix(r))(inside).as_matrix()
            positions=joints+np.einsum('tij,j->ti',rotations,lever)
        a30=_acceleration(positions,30.)
        result=np.column_stack([np.interp(t,time30,a30[:,k]) for k in range(3)])
    valid=np.ones(len(t),dtype=bool);valid[:3]=False;valid[-3:]=False
    return result,valid


def acceleration_metrics(prediction,observed,valid,thresholds=THRESHOLDS_M_S2,null_prediction=None):
    a,b=np.asarray(prediction,dtype=np.float64),np.asarray(observed,dtype=np.float64)
    mask=np.asarray(valid,dtype=bool)
    if a.shape!=b.shape or a.shape!=(len(mask),3) or not mask.any():raise ValueError('Shared valid physical acceleration required')
    if not np.isfinite(a[mask]).all() or not np.isfinite(b[mask]).all():raise ValueError('Nonfinite valid acceleration')
    error=np.linalg.norm(a-b,axis=-1);e=error[mask]
    result=dict(mean_error_m_s2=float(e.mean()),RMSE_m_s2=float(np.sqrt(np.square(e).mean())),
        P95_error_m_s2=float(np.quantile(e,.95)),max_error_m_s2=float(e.max()),
        valid_frames=int(mask.sum()),total_frames=len(mask),evaluation_coverage=float(mask.mean()),
        orientation_error_deg=None,full_IMU_success=None)
    result['curve']=[dict(threshold_m_s2=float(t),frame_failure_fraction=float(np.mean(e>t)),
        clip_failure_P95=int(result['P95_error_m_s2']>t),clip_failure_any=int(result['max_error_m_s2']>t)) for t in thresholds]
    if null_prediction is not None:
        n=np.asarray(null_prediction,dtype=np.float64)
        if n.shape!=a.shape:raise ValueError('Null predictor shape mismatch')
        denominator=float(np.square(n[mask]-b[mask]).sum(-1).mean())
        result['null_translation_RMSE_m_s2']=float(np.sqrt(denominator))
        result['translation_skill']=float(1-np.square(e).mean()/denominator) if denominator>1e-8 else None
    return result,error


def orientation_angles_deg(predicted,observed):
    """Only for independently reconstructed calibrated sensor rotations."""
    p,o=[np.asarray(v,dtype=np.float64) for v in (predicted,observed)]
    if p.shape!=o.shape or p.shape[-2:]!=(3,3):raise ValueError('Equal rotation sequences required')
    relative=p@o.swapaxes(-1,-2)
    skew=np.stack([relative[...,2,1]-relative[...,1,2],relative[...,0,2]-relative[...,2,0],relative[...,1,0]-relative[...,0,1]],-1)/2
    return np.rad2deg(np.arctan2(np.linalg.norm(skew,axis=-1),(np.trace(relative,axis1=-2,axis2=-1)-1)/2))
