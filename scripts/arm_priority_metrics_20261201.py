"""Source-paired decision rules for the two arm instructions."""
import numpy as np
from scipy.signal import find_peaks

from run_arm_text_probe_20261201 import factorial, kinematics, read

FAMILIES = {'count': ('repeat', 'once', 'bilateral_peaks'), 'height': ('up', 'down', 'overhead_fraction')}
PROMPTS = {'repeat': 'A person repeatedly raises and lowers both arms.',
           'once': 'A person raises and lowers both arms once.',
           'up': 'A person holds both hands above their head.',
           'down': 'A person holds both arms down at their sides.'}
METHODS = {'text': .25, 'fixed': .5, 'demo': 1.}


def behavioral(motion):
    values = kinematics(motion)
    pose = motion.astype(float)
    axis = pose[:,12] - pose[:,0]
    axis /= np.linalg.norm(axis,axis=1,keepdims=True)
    wrists = pose[:,[20,21]]
    heights = ((wrists-pose[:,9,None])*axis[:,None]).sum(-1)
    peaks = [len(find_peaks(h, prominence=.08, distance=6)[0]) for h in heights.T]
    assert min(peaks) == values['bilateral_peaks']
    above = ((wrists-pose[:,15,None])*axis[:,None]).sum(-1).min(axis=1)>0
    values.update(both_once=int(peaks==[1,1]), overhead_fraction=float(above.mean()),
                  root_travel_m=float(np.linalg.norm(np.diff(pose[:,0][:,[0,2]],axis=0),axis=-1).sum()))
    return values


def collect(root, plan, phase):
    return {mid: [read(root/str(j['sampling_seed'])/'records'/phase/(mid+'.json'))['metrics']
                  for j in plan['jobs']] for mid in plan['ids']}


def effect(rows, statistic):
    return factorial.interval([np.mean([statistic(r) for r in draws]) for draws in rows.values()])


def gate(root, plan):
    rows = collect(root,plan,'base')
    result = {}
    for family,(pos,neg,field) in FAMILIES.items():
        def contrast(row):
            return row[pos][field]-row[neg][field]
        difference = effect(rows,contrast)
        draws = [float(np.mean([contrast(rs[i]) for rs in rows.values()])) for i in range(len(plan['jobs']))]
        result[family] = dict(difference=difference,draw_means=draws,
                              passed=bool(difference['ci95'][0]>0 and min(draws)>0))
    return result


def aggregate(root, plan, gates):
    base = collect(root,plan,'base')
    paired = collect(root,plan,'priority') if any(v['passed'] for v in gates.values()) else {}
    def means(condition):
        return {k: float(np.mean([v[k] for v in condition])) for k in condition[0]}
    base_means = {tag: means([r[tag] for draws in base.values() for r in draws]) for tag in PROMPTS}
    cells, effects = {}, {}
    for family,(pos,neg,field) in FAMILIES.items():
        if not gates[family]['passed']:
            continue
        for tag in (pos,neg):
            cells[tag] = {m: means([r[tag][m] for draws in paired.values() for r in draws]) for m in METHODS}
        def separation(row,method):
            return row[pos][method][field]-row[neg][method][field]
        def demo_error(row,method):
            return (row[pos][method]['mean_side_rmse']+row[neg][method]['mean_side_rmse'])/2
        response = effect(paired,lambda r:separation(r,'text')-separation(r,'fixed'))
        rmse = effect(paired,lambda r:demo_error(r,'demo')-demo_error(r,'fixed'))
        effects[family] = dict(text_separation_text_minus_fixed=response,rmse_demo_minus_fixed=rmse,
                               both_directions_supported=bool(response['ci95'][0]>0 and rmse['ci95'][1]<0),
                               separation={m:effect(paired,lambda r:separation(r,m)) for m in METHODS},
                               rmse={m:effect(paired,lambda r:demo_error(r,m)) for m in METHODS})
        for tag in (pos,neg):
            effects[family][tag] = {method:{k:effect(paired,lambda r:r[tag][method][k]-r[tag]['fixed'][k])
                for k in ('both_repeat','both_once','overhead_fraction','mean_side_rmse','jerk',
                          'knee_p90_deg','root_travel_m')} for method in ('text','demo')}
    return dict(n=len(base),draws=len(plan['jobs']),gate=gates,base=base_means,cells=cells,effects=effects)
