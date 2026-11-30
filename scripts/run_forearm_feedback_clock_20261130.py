"""Isolate correction of a known IMU clock offset after generating with delayed inputs."""
import argparse
import fcntl
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import run_forearm_device_stress_20261126 as stress
import run_forearm_schedule_ablation_20261129 as study
from imu_observation_metrics_20261103_v3 import PRIMARY_OPERATOR, reconstruct_acceleration
from run_patent_forearm_overnight import artifact, compact, read, verify

dev=study.dev
DELAY=stress.PRIOR.parent/'patent-forearm-delay-20261126-v1'
OUT=study.OUT.parent/'patent-forearm-feedback-clock-20261130-v1'
ARMS=('unmodified','received','aligned','clean')
FIELDS=('affected_rmse','other_rmse','relative_accel_rmse','affected_interior_rmse',
        'received_time_rmse','jerk','matching','contact_coverage')


def prepare():
    delayed=read(DELAY/'plan.json')
    ids=delayed['ids']
    assert len(set(ids))==157 and delayed['levels']==[2,3] and len(delayed['jobs'])==9
    plan=dict(ids=ids,jobs=sorted(delayed['jobs'],key=lambda j:(j['training_seed'],j['sampling_seed'])),
              allocation=delayed['allocation'],delay_plan=artifact(DELAY/'plan.json'),
              implementation=artifact(Path(study.__file__)),source=artifact(Path(__file__)),
              synchronized_result=artifact(study.OUT/'terminal/summary.json'),
              review_ids=ids[:32],levels=delayed['levels'],arms=list(ARMS),fields=list(FIELDS))
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=plan:
        raise ValueError('Clock experiment plan changed')
    compact(OUT/'plan.json',plan)


def align_received(delayed,slot,lag):
    index=np.minimum(np.arange(len(delayed['timestamps']))+lag,len(delayed['timestamps'])-1)
    result=dict(delayed)
    for k in ('acceleration','orientation'):
        result[k]=delayed[k].copy()
        result[k][:,slot]=delayed[k][index,slot]
    return result


def correct(raw,fb):
    state=torch.from_numpy(raw.T.copy())[None,:,None].cuda()
    fb.trace.clear()
    state=fb(state,0)
    for _ in range(6):
        state=study.retain_local(state,fb(state,0),fb.sites[0])
    return study.features(state)


def sensor_errors(motion,item,cal,slot,lag):
    accel,valid=reconstruct_acceleration(motion[:,18+slot],item['orientation'][:,slot],
                        item['timestamps'].astype(float),cal['lever_m'][slot],PRIMARY_OPERATOR)
    squared=np.square(accel[valid]-item['acceleration'][valid,slot]).sum(1)
    return float(np.sqrt(squared.mean())),float(np.sqrt(squared[:-lag].mean()))


def report(groups,ids):
    values=np.array([[[[g[i][m][k] for k in FIELDS] for m in ARMS] for i in ids] for g in groups]).mean(0)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite clock metric')
    idx=np.random.default_rng(20261130).integers(len(ids),size=(5000,len(ids)))
    effects={}
    for a,b in (('received','unmodified'),('aligned','received'),('aligned','unmodified'),('aligned','clean')):
        delta=values[:,ARMS.index(a)]-values[:,ARMS.index(b)]
        ci=np.quantile(delta[idx].mean(1),[.025,.975],axis=0)
        effects[a+'_minus_'+b]={k:dict(mean=float(delta[:,j].mean()),ci95=ci[:,j].tolist()) for j,k in enumerate(FIELDS)}
    all_fields=(*FIELDS,'left_rmse','right_rmse')
    means={m:{k:float(np.mean([g[i][m][k] for g in groups for i in ids])) for k in all_fields} for m in ARMS}
    geometry={}
    for key in ('contact_coverage','contact_speed_m_s'):
        keep=[i for i in ids if all(g[i][m][key] is not None for g in groups for m in ARMS)]
        geometry[key]=dict(n=len(keep),means={m:float(np.mean([g[i][m][key] for g in groups for i in keep]))
                                                   for m in ARMS} if keep else {})
    return dict(n=len(ids),weight_draw_cells=len(groups),means=means,effects=effects,geometry=geometry)


def run(gpu):
    plan=read(OUT/'plan.json')
    verify(plan['source']);verify(plan['implementation'])
    lag=plan['levels'][gpu]
    name=('mild','large')[gpu]
    folder=OUT/str(50*lag)
    pub,_,norm,mean,std,_,cal=dev.assets()
    tasks={t['motion_id']:t for t in pub['examples']}
    assert len({tasks[i]['source_group_id'] for i in plan['ids']})==157
    evaluator,vec=dev.load_evaluator(pub,torch.device('cpu'))
    means=[mean,std]+[np.load(verify(pub['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
    groups={j['id']:{} for j in plan['jobs']}
    start=monotonic()
    done=0
    for mid in plan['ids']:
        task=tasks[mid]
        item=dev.read_item(task)
        alloc=plan['allocation'][mid]
        slot=alloc['slot']
        affected,other=('left_rmse','right_rmse') if slot==0 else ('right_rmse','left_rmse')
        delayed=stress.perturbed(item,norm,'delay',slot,lag,alloc['sign'])
        aligned=align_received(delayed,slot,lag)
        for k in ('acceleration','orientation'):
            np.testing.assert_array_equal(aligned[k][:-lag,slot],item[k][:-lag,slot])
            np.testing.assert_array_equal(aligned[k][:,1-slot],item[k][:,1-slot])
        feedback=[study.timing.bilateral.CommonDifferentialFeedback(signal,cal,mean,std,'cuda:0')
                  for signal in (delayed,aligned,item)]
        for pos,job in enumerate(plan['jobs']):
            key=job['id']
            path=folder/'records'/key/(mid+'.json')
            archive=read(DELAY/key/'records'/(mid+'.json'))
            raw_record=archive[name]
            clean_record=read(study.timing.OUT/'records'/key/(mid+'.json'))
            assert (mid,key,raw_record['checkpoint'],raw_record['noise'],task['input'])==(
                raw_record['mid'],clean_record['job'],job['checkpoint'],clean_record['noise'],clean_record['input'])
            if not path.exists():
                with np.load(verify(raw_record['source'])) as z:
                    raw=z['normalized'].copy()
                with np.load(verify(clean_record['paired'])) as z:
                    synced=z['normalized_humanml263'][0,:,0].T.copy()
                features=[raw,correct(raw,feedback[0]),correct(raw,feedback[1]),correct(synced,feedback[2])]
                te,me=dev.co_embeddings(evaluator,vec,[task]*4,features,means,dev.Counter())
                metrics,motions={},{}
                review=pos==0 and mid in plan['review_ids']
                for m,f,matching in zip(ARMS,features,np.linalg.norm(te-me,axis=1)):
                    motion,v=study.timing.evaluate(f,mean,std,item,cal)
                    original,interior=sensor_errors(motion,item,cal,slot,lag)
                    np.testing.assert_allclose(original,v[affected],atol=1e-7,rtol=0)
                    v.update(affected_rmse=v[affected],other_rmse=v[other],matching=float(matching),
                             affected_interior_rmse=interior,received_time_rmse=sensor_errors(motion,delayed,cal,slot,lag)[0])
                    metrics[m]=v
                    if review:
                        motions[m]=motion.round(4).tolist()
                clean_metrics=read(study.OUT/'terminal/records'/key/(mid+'.json'))['metrics']['limited7']
                for m,old in [('unmodified',raw_record['metrics']),('clean',clean_metrics)]:
                    for k in ('left_rmse','right_rmse','jerk','matching'):
                        np.testing.assert_allclose(metrics[m][k],old[k],atol=2e-4,rtol=1e-5)
                if review:
                    side=('左','右')[slot]
                    compact(folder/'review'/(mid+'.json'),dict(mid=mid,caption=f'{side}侧延迟 {50*lag} ms · '+task['caption'],
                            gt=item['gt'].round(4).tolist(),motions=motions,metrics=metrics))
                compact(path,dict(mid=mid,job=key,noise=clean_record['noise'],slot=slot,lag=lag,delayed=raw_record['source'],
                                  clean=clean_record['paired'],input=task['input'],metrics=metrics))
            row=read(path)
            assert (row['mid'],row['job'],row['noise'],row['slot'],row['lag'])==(mid,key,clean_record['noise'],slot,lag)
            groups[key][mid]=row['metrics']
            done+=1
        eta=round((monotonic()-start)*(1413-done)/done)
        compact(folder/'progress.json',dict(done=done,total=1413,eta_seconds=eta,mid=mid,updated=dev.now().isoformat()))
        print(f'{done}/1413 · {mid} · ETA {eta}s',flush=True)
    compact(folder/'summary.json',report(list(groups.values()),plan['ids']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('plan','0','1'))
    action=parser.parse_args().action
    if action=='plan':
        prepare()
    else:
        gpu=int(action)
        assert os.environ['CUDA_VISIBLE_DEVICES']==dev.GPU[gpu]
        torch.set_num_threads(2)
        with open('/tmp/itm-b0-'+dev.GPU[gpu]+'.lock','a') as lock,torch.inference_mode():
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(gpu)
