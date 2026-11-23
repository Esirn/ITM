"""Compare single corrections on identical generated motions at matched head error."""
import numpy as np
import torch
from itm.models.mdm_correction import ROOT, read, verify
from itm.models.inertial_sampling_feedback_20261105 import InertialPredictionFeedback
from itm.models.paired_challenge_feedback import SmoothObservationFeedback
from observable_text_night_common_20261106 import load_data
from run_paired_challenges_20261120 import BASE,HISTORY,tasks
from run_publication_test_main import compact

out=ROOT/'outputs/itm_rework/analysis/paired-challenges-20261120-v1'
plan=read(BASE)
data,mean,std,cal=load_data(plan)
passed=read(HISTORY/'full-m1-20261012-20261112/passes/strong.json')
rows=[]
for t in tasks(plan):
    if t['group']!='native':
        continue
    mid=t['motion_id']
    item=data[mid]
    hist=next(r for r in passed['rows'] if r['motion_id']==mid)
    with np.load(verify(hist['source'])) as z:
        head=torch.from_numpy(z['motion'][0,:,15]).double()
    kwargs=dict(timestamps=item['timestamps'],orientation=item['orientation'][:,4],acceleration=item['acceleration'][:,4],
                lever=cal['lever_m'][4],mean=mean,std=std,device='cpu',relative_damping=.001)
    base=InertialPredictionFeedback(mode='translation',**kwargs)
    smooth=SmoothObservationFeedback(**kwargs)
    r=base.a@head+base.b-base.observed
    def rms(v):
        return float(v.square().sum(-1).mean().sqrt())
    def update(c):
        delta=-.25*(c.lift@r)
        delta=delta-delta[:1]
        return delta*min(1.,.05/max(float(delta.norm(dim=-1).max()),1e-12))
    affine=torch.as_tensor(1.3+.27*item['timestamps'],dtype=torch.float64)
    invariance=float((base.a@affine).abs().max())
    assert invariance<.001
    if float(torch.quantile(r.norm(dim=-1),.95)) <= cal['thresholds_m_s2'][4]:
        rows.append(dict(mid=mid,active=False,affine_invariance=invariance))
        continue
    raw,sm=update(base),update(smooth)
    goal=rms(r+base.a@sm); low,high=0.,1.
    if not rms(r+base.a@raw)<=goal<=rms(r):
        rows.append(dict(mid=mid,active=True,matched=False,affine_invariance=invariance))
        continue
    for _ in range(45):
        v=(low+high)/2
        if rms(r+v*(base.a@raw))>goal:low=v
        else:high=v
    raw=raw*((low+high)/2)
    jerk=lambda d:float(torch.diff(d,n=3,dim=0).norm(dim=-1).mean()*20**3)
    error=abs(rms(r+base.a@raw)-goal)
    assert error<1e-7
    rows.append(dict(mid=mid,active=True,matched=True,RMSE=goal,absolute_mismatch=error,base_displacement_jerk=jerk(raw),smooth_displacement_jerk=jerk(sm),affine_invariance=invariance))
compact(out/'matched_single_step.json',dict(scope='Single correction on the same saved final strong prediction; per-source matched residual; correction jerk only',rows=rows))
print(rows)
