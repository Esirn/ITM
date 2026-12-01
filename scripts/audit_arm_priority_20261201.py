"""Audit the paired draws, source strata and lower-body changes using the stored predictions."""
import argparse
from pathlib import Path
from time import sleep

import numpy as np
import torch

from audit_arm_text_motion_20261201 import diagnostics
import run_arm_priority_20261201 as study
from run_arm_text_probe_20261201 import artifact,compact,factorial,prior,read,verify

OUT=study.OUT


def pelvis_relative_legs(motion):
    # Translation is removed; changes in world heading are retained.
    return motion[:,[1,2,4,5,7,8,10,11]]-motion[:,[0]]


def check_features(plan, phase, gates=None):
    tags=list(plan['prompts']) if phase=='base' else [t for f,(a,b,_) in study.metrics.FAMILIES.items()
                                                     if gates[f]['passed'] for t in (a,b)]
    methods=['off'] if phase=='base' else list(plan['methods'])
    pub,_,_,mean,std,_,cal=prior.assets()
    tasks={r['motion_id']:r for r in pub['examples']}
    rows={mid:[] for mid in plan['ids']}
    count=0
    digests=[]
    refs=[read(verify(j['references'])) for j in plan['jobs']]
    for mid in plan['ids']:
        task=tasks[mid]
        obs=prior.read_item(task)
        assert len({ref[mid]['noise'] for ref in refs})==len(refs)
        for job,ref in zip(plan['jobs'],refs):
            seed=job['sampling_seed']
            root=OUT/str(seed)
            rec=read(study.record_path(seed,phase,mid))
            assert (rec['noise'],rec['input'],rec['source_group'])==(ref[mid]['noise'],task['input'],task['source_group_id'])
            assert set(rec['metrics'])==set(tags)
            entry={}
            shared=read(root/'base'/'review'/(mid+'.json'))
            np.testing.assert_allclose(shared['gt'],obs['gt'],atol=.000051,rtol=0)
            for tag in tags:
                view=shared if phase=='base' else read(root/tag/'review'/(mid+'.json'))
                assert view['mid']==mid
                if phase!='base':
                    assert view['caption']==plan['prompts'][tag] and set(view['motions'])==set(methods)
                    np.testing.assert_allclose(view['gt'],obs['gt'],atol=.000051,rtol=0)
                    with np.load(root/'features'/mid/(tag+'_off.npz')) as base_file:
                        base_motion=prior.recover_from_ric_torch(torch.from_numpy(base_file['normalized']*std+mean)).numpy()
                entry[tag]={}
                for method in methods:
                    path=root/'features'/mid/(tag+'_'+method+'.npz')
                    with np.load(path) as z:
                        assert (str(z['noise']),str(z['caption']),str(z['method']))==(rec['noise'],plan['prompts'][tag],method)
                        features=z['normalized']
                    assert features.shape==(len(obs['gt']),263) and np.isfinite(features).all()
                    motion,sensed=factorial.study.timing.evaluate(features,mean,std,obs,cal)
                    values=study.metrics.behavioral(motion)
                    _,peaks=diagnostics(motion)
                    assert values['bilateral_peaks']==peaks[1]
                    values.update(sensed)
                    values['mean_side_rmse']=(values['left_rmse']+values['right_rmse'])/2
                    key=tag if phase=='base' else method
                    observed=rec['metrics'][tag] if phase=='base' else rec['metrics'][tag][method]
                    assert observed==view['metrics'][key]
                    np.testing.assert_allclose(view['motions'][key],motion,atol=.000051,rtol=0)
                    np.testing.assert_allclose([values[k] for k in study.FIELDS],[observed[k] for k in study.FIELDS],
                                               rtol=2e-6,atol=2e-5)
                    entry[tag][method]=dict(observed)
                    if phase!='base':
                        entry[tag][method]['leg_displacement_cm']=100*float(np.linalg.norm(
                            pelvis_relative_legs(motion)-pelvis_relative_legs(base_motion),axis=-1).mean())
                    digests.append(artifact(path)['sha256'])
                    count+=1
            rows[mid].append(entry)
    assert len(set(digests))==count
    return rows,count


def stratify(plan):
    pub=read(verify(plan['publication']))
    tasks={r['motion_id']:r for r in pub['examples']}
    out={}
    for mid in plan['ids']:
        obs=prior.read_item(tasks[mid])
        original=study.metrics.behavioral(obs['gt'])
        out[mid]=dict(repeats=bool(original['both_repeat']),above_half=bool(original['overhead_fraction']>=.5),
                      frames=len(obs['gt']),input=tasks[mid]['input'])
    protocol=dict(plan=artifact(OUT/'plan.json'),sources=out,analysis=artifact(Path(__file__)),
        definition='Supplementary source motion strata: both wrists repeat, and both wrists over head in at least half the source frames. Descriptive source geometry, no human conflict labels. Lower-body displacement is relative to the same text-only sample, subtracting pelvis translation, retaining heading.')
    path=OUT/'source_strata.json'
    if path.exists() and read(path)!=protocol:
        raise ValueError('Source-stratum protocol differs')
    compact(path,protocol)


def baseline(plan):
    rows,count=check_features(plan,'base')
    gate=read(OUT/'gate.json')
    for family,(pos,neg,field) in study.metrics.FAMILIES.items():
        direct=factorial.interval([np.mean([d[pos]['off'][field]-d[neg]['off'][field] for d in draws])
                                   for draws in rows.values()])
        np.testing.assert_allclose([direct['mean'],*direct['ci95']],
                                   [gate[family]['difference']['mean'],*gate[family]['difference']['ci95']])
    cells={tag:{k:float(np.mean([d[tag]['off'][k] for ds in rows.values() for d in ds])) for k in study.FIELDS}
           for tag in plan['prompts']}
    compact(OUT/'base_audit.json',dict(n=len(rows),features=count,base=cells,gate=gate,plan=artifact(OUT/'plan.json')))


def final(plan):
    summary=read(OUT/'summary.json')
    gates=summary['gate']
    source=read(OUT/'source_strata.json')
    verify(source['analysis'])
    subset={}
    spillover={}
    count=0
    if any(g['passed'] for g in gates.values()):
        rows,count=check_features(plan,'priority',gates)
        for family,(pos,neg,field) in study.metrics.FAMILIES.items():
            if not gates[family]['passed']: continue
            direct=study.metrics.effect(rows,lambda r:r[pos]['text'][field]-r[neg]['text'][field]
                                                      -r[pos]['fixed'][field]+r[neg]['fixed'][field])
            expected=summary['effects'][family]['text_separation_text_minus_fixed']
            np.testing.assert_allclose([direct['mean'],*direct['ci95']],[expected['mean'],*expected['ci95']])
            gains=study.metrics.effect(rows,lambda r:sum(r[t]['demo']['mean_side_rmse']-r[t]['fixed']['mean_side_rmse']
                                                        for t in (pos,neg))/2)
            exp=summary['effects'][family]['rmse_demo_minus_fixed']
            np.testing.assert_allclose([gains['mean'],*gains['ci95']],[exp['mean'],*exp['ci95']])
            grouping='repeats' if family=='count' else 'above_half'
            subset[family]={}
            for grp,groupval in [('present',True),('absent',False)]:
                ids=[mid for mid in rows if source['sources'][mid][grouping]==groupval]
                sr={i:rows[i] for i in ids}
                sfield='both_repeat' if family=='count' else field
                subset[family][grp]=dict(n=len(ids),ids=ids,positive_prompt={
                    m:study.metrics.effect(sr,lambda r:r[pos][m][sfield]) for m in plan['methods']} if ids else {})
            spillover[family]={method:study.metrics.effect(rows,lambda r:(r[pos][method]['leg_displacement_cm']
                +r[neg][method]['leg_displacement_cm'])/2) for method in plan['methods']}
    base=read(OUT/'base_audit.json')
    expected=plan['baseline_outputs']+plan['conditional_outputs_per_passing_family']*sum(g['passed'] for g in gates.values())
    assert base['features']+count==expected
    compact(OUT/'audit.json',dict(n=len(plan['ids']),base_count=base['features'],priority_count=count,
            total=expected,summary=artifact(OUT/'summary.json'),subgroups=subset,leg_displacement_cm=spillover))


def wait_for(name):
    while not (OUT/name).exists():
        for gpu in (0,1):
            path=OUT/str(gpu)/'progress.json'
            if path.exists() and read(path)['status']=='stopped':
                raise RuntimeError(read(path).get('error'))
        sleep(3)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['strata','watch','base','final'])
    arg=p.parse_args().action
    plan=read(OUT/'plan.json')
    torch.set_num_threads(1)
    if arg=='strata':stratify(plan)
    if arg in ('watch','base'):
        wait_for('gate.json');baseline(plan)
    if arg in ('watch','final'):
        wait_for('summary.json');final(plan)
