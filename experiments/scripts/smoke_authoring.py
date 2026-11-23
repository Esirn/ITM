"""Real API smoke on a labelled synthetic validation input; no participant data."""
from pathlib import Path
import hashlib,json,urllib.request
import numpy as np
out=Path(__file__).resolve().parents[1];ds=json.loads((out.parent/'outputs/itm_rework/data/transpose_sites_inputs_20261104_v1/dataset.json').read_text())
r=next(r for r in ds['records'] if r['split']=='val')
with np.load(r['input']['path']) as z:
    t=z['timestamps'].tolist()
    stream=dict(frame='model_world',gravity_removed=True,rotation_direction='segment_to_world',acceleration_units='m/s^2',time_s=t,world_linear_acceleration_m_s2=z['acceleration'][:,4].tolist(),segment_to_world=z['orientation'][:,4].tolist(),clock_alignment_id='synthetic',mount_calibration_id='synthetic')
rows=[]
for cond in ['text','imu','both']:
    payload=dict(participant='mechanical_smoke',task='B',condition=cond,frames=len(t),caption='a person waves with right hand.' if cond!='imu' else '',stream=stream if cond!='text' else None,seeds=[20261112,20261113] if cond=='both' else [20261112])
    req=urllib.request.Request('http://127.0.0.1:8011/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as response:result=json.load(response)
    for c in result['candidates']:
        m=np.asarray(c['motion'],dtype='float32')
        assert m.shape==(len(t),22,3) and np.isfinite(m).all()
        rows.append(dict(condition=cond,seed=c['seed'],noise=c['noise'],motion_sha256=hashlib.sha256(m.tobytes()).hexdigest(),frames=len(m),checkpoint=result['checkpoint'],request_seconds=result['seconds']))
assert len({r['noise'] for r in rows[:3]})==1 and len({r['motion_sha256'] for r in rows})==4
(out/'results/authoring_smoke.json').write_text(json.dumps(dict(input_kind='synthetic validation replay',motion_id=r['motion_id'],rows=rows),indent=2)+'\n')
print('Verified four generations through the study API.')
