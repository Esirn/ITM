"""Re-evaluate old/new IMU outputs against the same supplied observation."""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

EXP = Path(__file__).resolve().parents[1]
CFG = json.loads((EXP/'configs/rq2.json').read_text())
DATA = EXP.parent/'outputs/itm_rework/analysis'/CFG['run']


def scores(predicted, observed, valid):
    p, o = (np.asarray(x)[valid] for x in (predicted, observed))
    rmse = np.sqrt(np.mean(np.sum((p-o)**2, axis=1)))
    frames = np.flatnonzero(valid)
    peak = lambda v: frames[np.argmax(np.linalg.norm(v, axis=1))]
    return float(rmse), abs(int(peak(p))-int(peak(o)))/CFG['hz']


def main():
    rows = []
    for seed in CFG['train_seeds']:
        for draw in CFG['draws']:
            name = f'mismatched-{seed}-{draw}'
            load = lambda path: json.loads(path.read_text())
            swapped = load(DATA/'passes'/(name+'.json'))['rows']
            original = {r['motion_id']:r for r in load(DATA/'passes'/f'controlnet-{seed}-{draw}.json')['rows']}
            assert len({r['motion_id'] for r in swapped}) == len(swapped) == CFG['n_sources']
            for r in swapped:
                mid = r['motion_id']
                case = load(DATA/'cases'/name/(mid+'.json'))
                assert case['donor_id']==r['donor_id']!=mid and case['provenance']['random_plan_id']==r['random_plan_id']
                pred, base = case['curves']['input'], case['comparators']['controlnet']
                valid = np.asarray(pred['valid'],bool)
                assert np.array_equal(valid,base['valid'])
                a,t = scores(pred['predicted_acceleration'],case['observed_acceleration'],valid)
                b,u = scores(base['predicted_acceleration'],case['observed_acceleration'],valid)
                assert np.isclose(a,r['metrics']['input_acceleration_RMSE_m_s2']) and np.isclose(b,base['metrics']['RMSE_m_s2'])
                rows.append(dict(mid=mid,donor=r['donor_id'],seed=seed,draw=draw,noise=r['random_plan_id'],
                    rmse_original=b,rmse_swapped=a,peak_original=u,peak_swapped=t,
                    matching_original=original[mid]['metrics']['matching_score'],matching_swapped=r['metrics']['matching_score']))
    with (EXP/'results/rq2_rows.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    mids=sorted({r['mid'] for r in rows})
    assert len(mids)==CFG['n_sources'] and all(sum(r['mid']==m for r in rows)==9 for m in mids)
    boot=np.random.default_rng(CFG['bootstrap_seed']).integers(len(mids),size=(CFG['bootstrap_repeats'],len(mids)))
    stats={}
    fig,axes=plt.subplots(1,3,figsize=(10,3.4))
    for ax,key,unit in zip(axes,['rmse','peak','matching'],['Acceleration RMSE (m/s²)','Peak timing error (s)','Text Matching']):
        v=np.array([[np.mean([r[key+'_'+c] for r in rows if r['mid']==m]) for c in ['original','swapped']] for m in mids])
        d=v[:,1]-v[:,0]
        stats[key]=dict(original=v[:,0].mean(),swapped=v[:,1].mean(),difference=d.mean(),source_ci95=np.quantile(d[boot].mean(1),[.025,.975]).tolist())
        ax.scatter(*v.T,s=9,alpha=.55); lo,hi=v.min(),v.max();ax.plot([lo,hi],[lo,hi],color='gray');ax.set(xlabel='Original IMU',ylabel='Swapped IMU',title=unit)
    fig.tight_layout();fig.savefig(EXP/'figures/fixed-text.pdf')
    (EXP/'results/rq2.json').write_text(json.dumps(dict(sources=len(mids),outputs_paired=len(rows),metrics=stats),indent=2)+'\n')
    print(stats)


if __name__=='__main__':main()
