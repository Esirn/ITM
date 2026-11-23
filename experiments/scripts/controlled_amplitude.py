"""Isolate head translational acceleration amplitude at fixed text, rotation and timing."""
import json, urllib.request
from pathlib import Path
import numpy as np
from itm.models.mdm_correction import ROOT,read,verify
from overnight_control_helpers_20261104 import observation
from imu_observation_metrics_20261103_v3 import reconstruct_acceleration,PRIMARY_OPERATOR

EXP=Path(__file__).resolve().parents[1]
p=read(ROOT/'docs/itm_rework/protocol/observable_text_night_20261106_v1/plan.json')
cal=read(verify(p['calibration']))
lever=cal['lever_m'][4]; tau=cal['thresholds_m_s2'][4]
caption='a person moves to a steady rhythm.'
out=ROOT/'outputs/itm_rework/analysis/tochi-amplitude-20261120-v1'
out.mkdir(parents=True,exist_ok=False)
mids=[e['motion_id'] for e in p['conflict_selection']['selected'][:4]]
def save(name,value):
    path=out/name
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,allow_nan=False));temp.replace(path)
save('protocol.json',dict(motion_ids=mids,seed=20261112,checkpoint=p['model_by_seed']['20261012']['checkpoint'],caption=caption,scales=[.75,1.25],input='Scale only the translational component about the fixed rotation/lever term; same timestamps.'))
rows=[]
for mid in mids:
    with np.load(verify(p['native_by_id'][mid]['input'])) as z:
        a=z['acceleration'].copy();r=z['orientation'].copy();t=z['timestamps'].copy()
    b,valid=reconstruct_acceleration(np.zeros((len(t),3)),r[:,4],t,lever,PRIMARY_OPERATOR)
    # Outside operator support retain the original recorded input.
    samples=[]
    for scale in [.75,1.25]:
        obs=a.copy();obs[valid,4]=b[valid]+scale*(a[valid,4]-b[valid])
        stream=dict(frame='model_world',rotation_direction='segment_to_world',acceleration_units='m/s^2',gravity_removed=True,clock_alignment_id='dev-synthetic',mount_calibration_id='dev-synthetic',time_s=t.tolist(),world_linear_acceleration_m_s2=obs[:,4].tolist(),segment_to_world=r[:,4].tolist())
        payload=dict(participant='amplitude_probe',task='B',condition='both',frames=len(t),seeds=[20261112],caption=caption,stream=stream)
        req=urllib.request.Request('http://127.0.0.1:8011/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as response:gen=json.load(response)
        sample=gen['candidates'][0];motion=np.array(sample['motion'])
        met,hat,err,v=observation(motion,dict(orientation=r,acceleration=obs,timestamps=t),lever,tau)
        assert np.array_equal(v,valid)
        rms=lambda x:float(np.sqrt(np.sum(x*x,axis=1).mean()))
        rows.append(dict(mid=mid,scale=scale,noise=sample['noise'],input_rms=rms(obs[valid,4]-b[valid]),output_rms=rms(hat[valid]-b[valid]),rmse=met['RMSE_m_s2']))
        samples.append(dict(scale=scale,motion=sample['motion'],observed=obs[:,4].tolist(),predicted=hat.tolist(),valid=valid.tolist()))
    assert rows[-1]['noise']==rows[-2]['noise']
    save(mid+'.json',samples)
save('results.json',rows)
(EXP/'results/controlled_amplitude.json').write_text(json.dumps(rows,indent=2)+'\n')
print(rows)
