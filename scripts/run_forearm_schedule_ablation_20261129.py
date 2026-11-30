"""Paired terminal-step and common-translation ablations on frozen validation motions."""
import argparse
import fcntl
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import run_forearm_feedback_timing_20261129 as timing
from itm.models.inertial_observation_control import decode_humanml263_functional
from run_patent_forearm_overnight import artifact, compact, read, verify

dev = timing.prior
OUT = timing.OUT.parent / 'patent-forearm-schedule-ablation-20261129-v1'
METHODS = {'early': ('paired','post1','early6','during7'),
           'terminal': ('post1','post3','post7','limited7')}
ARM_JOINTS = (18, 19, 20, 21)


def freeze_plan():
    old = read(timing.OUT/'plan.json')
    plans = [read(verify(entry)) for entry in old['parents']]
    jobs = sorted(plans[0]['grid'],key=lambda j:(j['training_seed'],j['sampling_seed']))
    assert len(old['ids']) == 157 and len(jobs) == 9
    plan = dict(ids=old['ids'],review_ids=old['review_ids'],early_ids=old['ids'][:32],
                early_jobs=[j['id'] for j in jobs if j['sampling_seed']==20261112],
                jobs=jobs, methods=METHODS, steps=list(timing.FEEDBACK_STEPS),
                prior_plan=artifact(timing.OUT/'plan.json'),prior_summary=artifact(timing.OUT/'summary.json'),
                source=artifact(Path(__file__)),calibration=old['calibration'],review_job=old['review_job'])
    if (OUT/'plan.json').exists():
        if read(OUT/'plan.json') != dict(plan,methods={k:list(v) for k,v in METHODS.items()}):
            raise ValueError('Protocol changed')
    else:
        compact(OUT/'plan.json',plan)


def retain_local(state, candidate, site):
    """Write back only elbow/wrist local displacement and its velocity increment."""
    if state is candidate:
        return state
    base = state[0,:,0].T.double()*site.std + site.mean
    full = candidate[0,:,0].T.double()*site.std + site.mean
    delta = full - base
    output = base.clone()
    # RIC horizontal positions are pelvis-relative, heights are in world coordinates.
    pos = delta[:,4:67].reshape(-1,21,3)[:,[j-1 for j in ARM_JOINTS]].clone()
    pos[:,:,1] -= delta[:,3,None]
    output[:,4:67].reshape(-1,21,3)[:,[j-1 for j in ARM_JOINTS]] += pos
    velocity = delta[:,193:259].reshape(-1,22,3)
    output[:,193:259].reshape(-1,22,3)[:,ARM_JOINTS] += velocity[:,ARM_JOINTS]-velocity[:,0:1]
    normalized = ((output-site.mean)/site.std).T[None,:,None].to(state)
    pose = decode_humanml263_functional(base)
    combined = decode_humanml263_functional(full)
    local = decode_humanml263_functional(normalized[0,:,0].T.double()*site.std+site.mean)
    expected = combined - pose - (combined-pose)[:,0:1]
    torch.testing.assert_close(local-pose,expected,rtol=0,atol=2e-5)
    return normalized


def features(state):
    return state[0,:,0].T.cpu().numpy().copy()


def summary(groups, ids, methods):
    result = dev.first.summarize(groups,ids,methods)
    result['weight_draw_cells'] = result.pop('weights')
    rng = np.random.default_rng(20261129)
    geometry = {}
    for field in dev.repeat.QUALITY:
        keep = [i for i in ids if all(g[i][m][field] is not None for g in groups for m in methods)]
        detail = {'n':len(keep)}
        if keep:
            x = np.array([[[g[i][m][field] for m in methods] for i in keep] for g in groups]).mean(0)
            detail['means'] = dict(zip(methods,x.mean(0).tolist()))
            differences = x[:,-1,None]-x[:,:-1]
            resamples = rng.integers(len(keep),size=(5000,len(keep)))
            intervals = np.quantile(differences[resamples].mean(1),[.025,.975],axis=0)
            detail['last_minus'] = {m:dict(mean=float(differences[:,j].mean()),ci95=intervals[:,j].tolist())
                                    for j,m in enumerate(methods[:-1])}
        geometry[field]=detail
    result['geometry']=geometry
    return result


def run(gpu):
    plan=read(OUT/'plan.json')
    verify(plan['source'])
    pub,base,norm,mean,std,texts,cal=dev.assets()
    assert plan['calibration']==base['calibration']
    tasks={r['motion_id']:r for r in pub['examples']}
    assert len({tasks[i]['source_group_id'] for i in plan['ids']})==157
    means=[mean,std]+[np.load(verify(pub['semantic_assets'][k])).astype(np.float32)
                      for k in ('evaluator_mean','evaluator_std')]
    evaluator,vec=dev.load_evaluator(pub,torch.device('cpu'))
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    for study in METHODS:
        ids=(plan['early_ids'] if study=='early' else plan['ids'])[gpu::2]
        jobs=[j for j in plan['jobs'] if study=='terminal' or j['id'] in plan['early_jobs']]
        start=monotonic()
        done=0
        total=len(ids)*len(jobs)
        for job in jobs:
            key=job['id']
            refs=read(verify(job['references']))
            if study=='early':
                model,diff,encoder,backbone=dev.load_model(pub,job,mean,std,'cuda:0')
                assert diff.posterior_mean_coef1[0] == np.float64(1.) or np.isclose(diff.posterior_mean_coef1[0],1.,atol=1e-12,rtol=0)
                assert abs(diff.posterior_mean_coef2[0])<1e-12
            for mid in ids:
                receipt=OUT/study/'records'/key/(mid+'.json')
                old=read(timing.OUT/'records'/key/(mid+'.json'))
                task=tasks[mid]
                assert (old['mid'],old['job'],old['noise'],old['input'],old['paired'])==(
                    mid,key,refs[mid]['noise'],task['input'],refs[mid]['source'])
                if not receipt.exists():
                    item=dev.read_item(task)
                    with np.load(verify(old['paired'])) as data:
                        raw=data['normalized_humanml263'][0,:,0].T.copy()
                    fb=timing.bilateral.CommonDifferentialFeedback(item,cal,mean,std,'cuda:0')
                    state=torch.from_numpy(raw.T.copy())[None,:,None].cuda()
                    review=key==plan['review_job'] and mid in plan['review_ids']
                    gap=None
                    if study=='early':
                        y=dev.conditions(item,norm,task,texts[mid],'paired',encoder,'cuda:0')
                        pred,rng=dev.sample_feedback_ddpm(model,diff,y=y,lengths=y['lengths'],
                            case_ids=['publication-head-val-'+mid],sample_seed=job['sampling_seed'],
                            backbone_id=pub['common']['backbone']['sha256'],feedback=fb,
                            feedback_steps=timing.FEEDBACK_STEPS[:-1])
                        assert rng[0]['random_plan_id']==old['noise']
                        assert [t['step'] for t in fb.trace]==list(timing.FEEDBACK_STEPS[:-1])
                        early=features(pred)
                        full=features(fb(pred,0))
                        with np.load(verify(old['during7'])) as data:
                            gap=float(np.abs(data['normalized']-full).max())
                        if not np.isfinite(gap) or gap>3e-4:
                            raise ValueError(f'Full schedule replay differs: {gap}')
                        inputs=dict(early6=early)
                        if review:
                            inputs.update(paired=raw,post1=features(fb(state,0)),during7=full)
                    else:
                        once=fb(state,0)
                        common=limited=once
                        for n in range(2,8):
                            common=fb(common,0)
                            limited=retain_local(limited,fb(limited,0),fb.sites[0])
                            if n==3:
                                third=features(common)
                        inputs=dict(post3=third,limited7=features(limited))
                        if review or mid==ids[0]:
                            inputs.update(post1=features(once),post7=features(common))
                    met={m:old['metrics'][m] for m in METHODS[study] if m in old['metrics']}
                    te,me=dev.co_embeddings(evaluator,vec,[task]*len(inputs),list(inputs.values()),means,dev.Counter())
                    motions={}
                    for (arm,f),matching in zip(inputs.items(),np.linalg.norm(te-me,axis=1)):
                        motion,values=timing.evaluate(f,mean,std,item,cal)
                        values['matching']=float(matching)
                        if arm in met:
                            for field in dev.first.FIELDS:
                                np.testing.assert_allclose(values[field],met[arm][field],atol=2e-4,rtol=1e-5)
                        met[arm]=values
                        if review:
                            motions[arm]=motion.round(4).tolist()
                    if study=='terminal':
                        for field in ('contact_coverage','contact_speed_m_s','penetration_m'):
                            a,b=met['post1'][field],met['limited7'][field]
                            if a is None or b is None:
                                assert a is b
                            else:
                                np.testing.assert_allclose(a,b,rtol=0,atol=2e-6)
                    if review:
                        compact(OUT/study/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],
                            gt=item['gt'].round(4).tolist(),motions=motions,metrics=met))
                    compact(receipt,dict(mid=mid,job=key,input=task['input'],noise=old['noise'],
                        replay_max_abs=gap,metrics=met))
                done+=1
                elapsed=monotonic()-start
                progress=dict(study=study,done=done,total=total,eta_seconds=round(elapsed*(total-done)/done),
                              mid=mid,updated=dev.now().isoformat())
                compact(OUT/study/str(gpu)/'progress.json',progress)
                if study=='early' or done%10==0 or done==total:
                    print(study,mid,f'{done}/{total}',f"ETA {progress['eta_seconds']}s",flush=True)
            if study=='early':
                del model,diff,encoder,backbone
                torch.cuda.empty_cache()
        with open(OUT/study/'merge.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            stats=[OUT/study/str(j)/'progress.json' for j in (0,1)]
            if all(path.exists() and read(path)['done']==read(path)['total'] for path in stats):
                population=plan['early_ids'] if study=='early' else plan['ids']
                groups=[{i:read(OUT/study/'records'/j['id']/(i+'.json'))['metrics'] for i in population} for j in jobs]
                compact(OUT/study/'summary.json',summary(groups,population,METHODS[study]))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('plan','0','1'))
    action=parser.parse_args().action
    if action=='plan':
        freeze_plan()
    else:
        gpu=int(action)
        assert os.environ['CUDA_VISIBLE_DEVICES']==dev.GPU[gpu]
        torch.set_num_threads(2)
        with open('/tmp/itm-b0-'+dev.GPU[gpu]+'.lock','a') as lock,torch.inference_mode():
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(gpu)
