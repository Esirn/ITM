import csv,itertools,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from itm.models.mdm_correction import read,verify
from overnight_control_helpers_20261104 import observation
from publication_multimodality_metrics import bootstrap_means

EXP=Path(__file__).resolve().parents[1]
cfg=read(EXP/'configs/candidate_screen.json')
base=EXP.parent/'outputs/itm_rework/analysis/publication-multimodality-20261019-v1/passes'
plan=read(EXP.parent/'docs/itm_rework/protocol/observable_text_night_20261106_v1/plan.json')
cal=read(verify(plan['calibration']))
tau=cal['thresholds_m_s2'][4]
groups=defaultdict(list)
for d in cfg['draws']:
    for r in read(base/f"{cfg['arm']}-{cfg['seed']}-{d}.json")['rows']:
        groups[r['motion_id']].append(r)
assert len(groups)==32
results=[]
for mid,rows in sorted(groups.items()):
    assert len({r['sampling_seed'] for r in rows})==len(rows)==10 and all(r['input']==rows[0]['input'] for r in rows)
    with np.load(verify(rows[0]['input'])) as item:
        poses=[];errors=[]
        for r in rows:
            with np.load(verify(r['source'])) as z:m=z['motion'][0].astype(float)
            errors.append(observation(m,item,cal['lever_m'][4],tau)[0]['RMSE_m_s2'])
            poses.append((m-m[:,:1])[:,[i for i in range(1,22) if i!=15]])
    for mult,dist in itertools.product(cfg['acceleration_tolerance_multipliers'],cfg['distinct_unobserved_rms_m']):
        usable=[i for i,r in enumerate(rows) if errors[i]<=mult*tau and r['metrics']['matching_score']<=cfg['max_matching'] and r['metrics']['jerk_absolute_m_s3']<=cfg['max_jerk_m_s3']]
        for i,r in enumerate(rows):
            distances=[np.sqrt(np.mean(np.sum((poses[i]-poses[j])**2,axis=-1))) for j in usable if i!=j]
            results.append(dict(source=mid,draw=r['sampling_seed'],multiplier=mult,separation_m=dist,acc_rmse=errors[i],matching=r['metrics']['matching_score'],jerk=r['metrics']['jerk_absolute_m_s3'],passes=i in usable,has_distinct_valid_peer=i in usable and max(distances,default=0)>=dist))
with (EXP/'results/candidate_rows.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
summary=[]
for mult,dist in itertools.product(cfg['acceleration_tolerance_multipliers'],cfg['distinct_unobserved_rms_m']):
    chosen=[r for r in results if r['multiplier']==mult and r['separation_m']==dist]
    by=[np.mean([r['has_distinct_valid_peer'] for r in chosen if r['source']==mid]) for mid in sorted(groups)]
    summary.append(dict(rmse_limit=mult*tau,separation_m=dist,eligible=sum(r['passes'] for r in chosen),distinct=int(sum(r['has_distinct_valid_peer'] for r in chosen)),total=len(chosen),fraction=np.mean(by),source_ci95=bootstrap_means(by)))
(EXP/'results/candidate_screen.json').write_text(json.dumps(summary,indent=2)+'\n')
print(summary)
