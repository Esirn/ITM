"""Four-source synthetic temporal perturbation pilot using the same study endpoint."""
import json,urllib.request
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scipy.spatial.transform import Rotation,Slerp
from itm.models.mdm_correction import ROOT,read,verify
from overnight_control_helpers_20261104 import observation
EXP=Path(__file__).resolve().parents[1]
plan=read(ROOT/'docs/itm_rework/protocol/observable_text_night_20261106_v1/plan.json')
cal=read(verify(plan['calibration']))
out=ROOT/'outputs/itm_rework/analysis/tochi-timing-20261121-v1'
out.mkdir(parents=True,exist_ok=False)
rows=[]
def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False));tmp.replace(path)
mids=[e['motion_id'] for e in plan['conflict_selection']['selected'][:4]]
save(out/'protocol.json',dict(mids=mids,variants=['clean','lag150ms','drop10pct','10Hz'],seed=20261112,caption='a person moves to a steady rhythm.',training_seed=20261012,checkpoint=plan['model_by_seed']['20261012']['checkpoint'],scope='Synthetic transmission, same prompt and noise per source.'))
for mid in mids:
    with np.load(verify(plan['native_by_id'][mid]['input'])) as z:a,r,t=[z[k].copy() for k in ('acceleration','orientation','timestamps')]
    n=len(t);cases=[];noises=set()
    for variant in ['clean','lag150ms','drop10pct','10Hz']:
        acc,rot=a.copy(),r.copy();indices=np.arange(n);keep=indices
        if variant=='lag150ms':
            shift=np.maximum(0,indices-3);acc[:,4],rot[:,4]=a[shift,4],r[shift,4]
        if variant in ['drop10pct','10Hz']:
            if variant=='drop10pct':
                rng=np.random.default_rng(20261121+int(mid));drop=rng.choice(indices[1:-1],round(n*.1),replace=False)
                keep=np.setdiff1d(indices,drop);low=a[keep,4]
            else:
                keep=indices[::2];low=resample_poly(a[:,4],1,2,axis=0,padtype='line')
            # Hold final sample where the decimated stream ends before the model grid.
            acc[:,4]=np.column_stack([np.interp(t,t[keep],low[:,k]) for k in range(3)])
            rot[:,4]=Slerp(t[keep],Rotation.from_matrix(r[keep,4]))(np.clip(t,t[keep[0]],t[keep[-1]])).as_matrix()
        sample=dict(time_s=t.tolist(),world_linear_acceleration_m_s2=acc[:,4].tolist(),segment_to_world=rot[:,4].tolist(),frame='model_world',gravity_removed=True,rotation_direction='segment_to_world',acceleration_units='m/s^2',mount_calibration_id='synthetic',clock_alignment_id='synthetic')
        payload=dict(participant='synthetic',task='B',condition='both',frames=n,stream=sample,caption='a person moves to a steady rhythm.',seeds=[20261112])
        req=urllib.request.Request('http://localhost:8011/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as res:c=json.load(res)['candidates'][0]
        m=np.asarray(c['motion']);noises.add(c['noise'])
        scores={}
        for label,rr,aa in [('clean',r,a),('supplied',rot,acc)]:
            score,_,_,_=observation(m,dict(orientation=rr,acceleration=aa,timestamps=t),cal['lever_m'][4],cal['thresholds_m_s2'][4])
            scores[label]=score['RMSE_m_s2']
        row=dict(mid=mid,variant=variant,noise=c['noise'],clean_rmse=scores['clean'],supplied_rmse=scores['supplied'],jerk=np.linalg.norm(np.diff(m,n=3,axis=0)*20**3,axis=-1).mean())
        rows.append(row);cases.append(dict(**row,motion=c['motion'],kept_input_indices=keep.tolist()))
    assert len(noises)==1
    save(out/(mid+'.json'),cases)
save(out/'results.json',rows);save(EXP/'results/timing_robustness.json',rows)
