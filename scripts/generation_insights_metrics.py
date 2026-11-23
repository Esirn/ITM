"""Descriptive views of frozen outputs; these do not redefine formal metrics."""
import numpy as np
from scipy.signal import find_peaks
from publication_head_full_metrics import fid_low_rank


def fid_components(real, generated):
    a,b=[np.asarray(x,dtype=np.float64) for x in (real,generated)]
    total=fid_low_rank(a,b)
    mean=float(np.square(a.mean(0)-b.mean(0)).sum())
    covariance=total-mean
    if covariance < -1e-8:raise ValueError('Negative covariance contribution')
    return dict(total=total,mean_shift=mean,covariance_shift=max(covariance,0.))


def fit_gt_pca(gt):
    gt=np.asarray(gt,dtype=np.float64)
    center=gt.mean(0)
    _,singular,basis=np.linalg.svd(gt-center,full_matrices=False)
    axes=basis[:2].copy()
    for axis in axes:
        if axis[np.argmax(np.abs(axis))]<0:axis*=-1
    return center,axes,(singular[:2]**2/np.square(singular).sum())


def temporal_signals(motion,gt,fps=20.):
    motion,gt=[np.asarray(x,dtype=np.float64) for x in (motion,gt)]
    if motion.shape!=gt.shape or motion.ndim!=3 or motion.shape[1:]!=(22,3):raise ValueError('Paired full22-joint clips required')
    signals={};diagnostics={}
    for name,joint in [('left_ankle',7),('right_ankle',8),('pelvis',0),('head',15)]:
        y,target=motion[:,joint,1],gt[:,joint,1]
        peaks,_=find_peaks(y,prominence=.15,distance=max(1,round(.4*fps)))
        troughs,_=find_peaks(-y,prominence=.15,distance=max(1,round(.4*fps)))
        signals[name]=y.tolist()
        diagnostics[name]=dict(height_RMSE_m=float(np.sqrt(np.square(y-target).mean())),
            maximum_height_time_s=float(np.argmax(y)/fps),GT_maximum_height_time_s=float(np.argmax(target)/fps),
            maximum_height_time_error_s=float((np.argmax(y)-np.argmax(target))/fps),
            height_peak_candidate_frames=peaks.tolist(),height_trough_candidate_frames=troughs.tolist(),
            height_peak_candidate_count=len(peaks),height_peak_prominence_m=.15,height_peak_minimum_separation_s=.4)
    # A descriptive first-depth crossing, relative to each motion's own start.
    # Threshold and observation window depend on GT only; never align or warp time.
    gt_initial=float(gt[:5,0,1].mean());gt_jump=int(np.argmax(gt[:,0,1]))
    depth=max(gt_initial-float(gt[:max(gt_jump+1,1),0,1].min()),0.)
    threshold=.5*depth
    initial=float(motion[:5,0,1].mean())
    crossing=np.flatnonzero(initial-motion[:max(gt_jump+1,1),0,1]>threshold) if threshold>.02 else []
    diagnostics['pelvis']['first_half_GT_depth_crossing_s']=float(crossing[0]/fps) if len(crossing) else None
    diagnostics['pelvis']['GT_depth_threshold_m']=threshold
    diagnostics['pelvis']['depth_crossing_scope']='Relative to own initial5-frame height, before GT maximum pelvis height; proxy only.'
    return dict(signals=signals,diagnostics=diagnostics)
