"""Check the peak threshold against saved motion and measure whether the wrists stay down."""
import argparse

import numpy as np
import torch
from scipy.signal import find_peaks

import probe_arm_clause_order_20261201 as order
import run_arm_text_probe_20261201 as first
from run_arm_text_probe_20261201 import compact, factorial, prior, read

PROMINENCES = (.06,.08,.12)


def diagnostics(motion):
    p=motion.astype(float)
    axis=p[:,12]-p[:,0]
    axis/=np.linalg.norm(axis,axis=-1,keepdims=True)
    height=np.sum((p[:,[20,21]]-p[:,9,None])*axis[:,None],axis=-1)
    reach=p[:,[20,21]]-p[:,[16,17]]
    reach_norm=np.linalg.norm(reach,axis=-1)
    if np.min(reach_norm)<1e-6:
        raise ValueError('Degenerate shoulder-to-wrist vector')
    cos=np.sum(-axis[:,None]*reach,axis=-1)/reach_norm
    angle=np.rad2deg(np.arccos(np.clip(cos,-1,1)))
    angles=float(angle.mean())
    peaks=[min(len(find_peaks(h,prominence=prom,distance=6)[0]) for h in height.T) for prom in PROMINENCES]
    return angles,peaks


def audit(root):
    pub,_,_,mean,std,_,_=prior.assets()
    plan=read(root/'plan.json')
    ids=plan['ids']
    lengths={t['motion_id']:t['frames'] for t in pub['examples']}
    angles={tag:[] for tag in plan['prompts']}
    peaks={tag:[] for tag in plan['prompts']}
    for mid in ids:
        row=read(root/'records'/(mid+'.json'))
        for tag in plan['prompts']:
            with np.load(root/'features'/mid/(tag+'.npz')) as z:
                motion=prior.recover_from_ric_torch(torch.from_numpy(z['normalized']*std+mean)).numpy()
            assert len(motion)==lengths[mid]
            tilt,count=diagnostics(motion)
            assert count[1]==row['metrics'][tag]['bilateral_peaks']
            angles[tag].append(tilt)
            peaks[tag].append(count)
    groups={'all':np.ones(len(ids),dtype=bool),'at_least_4s':np.array([lengths[i]>=80 for i in ids])}
    table={}
    for key,keep in groups.items():
        table[key]={}
        for tag in peaks:
            counts=np.asarray(peaks[tag])[keep]
            table[key][tag]=dict(n=int(keep.sum()),repeated_fraction=(counts>=2).mean(0).tolist(),
                                 mean_downward_angle_deg=float(np.mean(np.asarray(angles[tag])[keep])))
    position={}
    for tag in plan['prompts']:
        if tag.endswith('_side'):
            prefix=tag[:-4]
            close=np.array(angles[tag])
            position[prefix+'side_minus_raise']=factorial.interval(close-np.array(angles[prefix+'raise']))
            if prefix+'free' in angles:
                position[prefix+'side_minus_free']=factorial.interval(close-np.array(angles[prefix+'free']))
    compact(root/'geometry_audit.json',dict(n=len(ids),prominences_m=PROMINENCES,groups=table,
                                           wrist_down_angle_contrasts_deg=position))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['main','order'])
    args=p.parse_args()
    torch.set_num_threads(1)
    audit(first.OUT if args.stage=='main' else order.OUT)
