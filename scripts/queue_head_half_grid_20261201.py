"""After the forearm grid, compare half and full test-time guidance of two head models."""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic,sleep

import numpy as np
import torch

import run_forearm_half_grid_20261201 as predecessor
import run_publication_test_main as native
from observable_text_night_common_20261106 import edited_metrics
from run_forearm_half_grid_20261201 import artifact, compact, dose, factorial, prior, read, verify

OUT = predecessor.OUT.parent/'head-half-grid-20261201-v1'
ARCH = ('absolute','controlnet')
FIELDS = ('head_acceleration_RMSE_m_s2','matching','jerk_absolute_m_s3','height_contact_coverage','floor_penetration_mean_proxy_m')
METHODS = ('full','half')


def prepare():
    source = read(predecessor.OUT/'plan.json')
    test = read(verify(source['test_plan']))
    examples = {t['motion_id']:t for t in test['examples']}
    with np.load(verify(source['cache'])) as z:
        hashes = {i:native.array_sha(t) for i,t in zip(z['ids'].tolist(),z['text'])}
    cells = {a:{} for a in ARCH}
    for arch in ARCH:
        for job in (j for j in test['jobs'] if j['arm']==arch):
            entry = artifact(Path(test['analysis_directory'])/'rows'/(job['id']+'.json'))
            cell = cells[arch].setdefault(job['population'],dict(job=job,receipts=[],ids=[]))
            rows = read(entry['path'])['rows']
            for r in rows:
                mid = r['motion_id']
                assert (r['checkpoint'],r['training_seed'],r['sampling_seed'],r['arm'])==(job['checkpoint'],job['training_seed'],job['sampling_seed'],arch)
                assert r['input']==examples[mid]['input'] and r['text_embedding_sha256']==hashes[mid]
                assert Path(r['source']['path']).is_file()
                cell['ids'].append(mid)
            cell['receipts'].append(entry)
        assert len(cells[arch])==9
        for c in cells[arch].values():
            assert len(c.pop('ids'))==512
            rows=get_rows(c)
            assert set(rows)==set(source['ids'])
            verify(c['job']['checkpoint'])
    plan=dict(ids=source['ids'],review_ids=source['review_ids'],cells=cells,deadline=source['deadline'],
        predecessor=artifact(predecessor.OUT/'plan.json'),test=source['test_plan'],cache=source['cache'],calibration=source['calibration'],
        code=artifact(Path(__file__)),strengths=[1,.5],text_scale=2.5,post_correction=False,new_samples=9216,
        primary=['head_acceleration_RMSE_m_s2','matching'],formal_test_admitted=test['formal_test_admitted'])
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=plan:
        raise ValueError('Frozen successor differs')
    compact(OUT/'plan.json',plan)


def get_rows(cell):
    rows = {}
    for ref in cell['receipts']:
        for row in read(verify(ref))['rows']:
            mid = row['motion_id']
            assert mid not in rows
            rows[mid] = row
    return rows


def update(arch,**data):
    compact(OUT/arch/'progress.json',dict(**data,updated=prior.now().isoformat()))


def wait_for_predecessor(arch,plan,deadline):
    update(arch,status='waiting',done=0,total=4608)
    while prior.now()<deadline:
        receipt=predecessor.OUT/'completion.json'
        if receipt.exists():
            proof=read(receipt)
            assert proof['new_samples']==6144 and proof['cells']==57
            for f in proof['reports']:
                verify(f)
            return
        for gpu in (0,1):
            f=predecessor.OUT/str(gpu)/'progress.json'
            if f.exists() and read(f).get('status')=='stopped':
                raise RuntimeError('Forearm predecessor stopped; see its GPU log')
        sleep(20)
    raise RuntimeError('Authorized window expired before start')


def head_condition(task,embedding,encoder):
    item=native.load_item(task)
    item['sensor_mask']=np.array([False,False,False,False,True,False])
    _,y=native.batch_inputs([dict(item,motion=np.zeros((task['frames'],263),np.float32))],
                            [dict(text_present=True,imu_present=True)],'cuda:0')
    y['imu_control'],y['imu_condition_present']=native.encode_control(encoder,y,mode='none')
    y.update(text_embed=torch.from_numpy(embedding[None,None]).cuda(),imu_control_mode='none',
             text_scale=2.5,imu_scale=.5,joint_scale=.5,backbone_bypass=torch.zeros(1,dtype=torch.bool,device='cuda:0'))
    del y['imu_reference']
    return item,y


def draw(job,task,model,diffusion,y,scale,backbone,noise):
    condition=dict(y,imu_scale=scale,joint_scale=scale)
    value,streams=prior.sample_addressed_ddpm(model,diffusion,y=condition,lengths=y['lengths'],
        case_ids=['publication-head-test-'+task['motion_id']],sample_seed=job['sampling_seed'],backbone_id=backbone)
    assert streams[0]['random_plan_id']==noise
    return value[0,:,0].T.cpu().numpy().copy()


def report(groups,ids):
    values=np.asarray([[[[g[i]['metrics'][m][k] for k in FIELDS] for m in METHODS] for i in ids] for g in groups]).mean(0)
    assert np.isfinite(values).all()
    return dict(n=len(ids),cells=len(groups),means={m:dict(zip(FIELDS,values[:,j].mean(0).tolist())) for j,m in enumerate(METHODS)},
        half_minus_full={k:factorial.interval(values[:,1,j]-values[:,0,j]) for j,k in enumerate(FIELDS)})


def run(arch,plan,deadline):
    test=read(verify(plan['test']))
    tasks={t['motion_id']:t for t in test['examples']}
    order=list(tasks)
    ds=read(verify(test['dataset']))
    mean,std=[np.load(verify(ds[k])).astype(np.float32) for k in ('motion_mean','motion_std')]
    cal=read(verify(plan['calibration']))
    with np.load(verify(plan['cache'])) as z:
        text=dict(zip(z['ids'].tolist(),z['text']))
    with np.load(verify(test['semantic_reference'])) as z:
        assert z['ids'].tolist()==order
        gt,te_ref=z['gt'].copy(),z['text'].copy()
    ref=dict(zip(order,te_ref))
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(2)
    ev=factorial.evaluation(test,mean,std)
    groups,pops=[],[]
    base=OUT/arch
    fresh=done=0
    start=monotonic()
    for j,(name,cell) in enumerate(sorted(plan['cells'][arch].items())):
        job=cell['job']
        refs=get_rows(cell)
        model,diff,_,encoder,original,_,_=native.load_architecture(test,job,mean,std)
        guided=native.make_text_imu_guidance_model(model,mode='factorized',branch_execution='batched',bypass_encoder=original).eval()
        root=base/name
        group={}
        for i,mid in enumerate(plan['ids']):
            path=root/'records'/(mid+'.json')
            task=tasks[mid]
            old=refs[mid]
            if path.exists():
                row=read(path)
                assert (row['source'],row['noise'],row['input'],row['checkpoint'])==(old['source'],old['random_plan_id'],task['input'],job['checkpoint'])
            else:
                if prior.now()>=deadline or shutil.disk_usage(OUT).free<800*1024**2:
                    raise RuntimeError('Window ended or disk below 800 MiB; retained receipts')
                item,y=head_condition(task,text[mid],encoder)
                with np.load(verify(old['source'])) as z:
                    full=z['normalized_humanml263'][0,:,0].T.copy()
                if i==0 and j==0:
                    replay=draw(job,task,guided,diff,y,1.,test['common']['backbone']['sha256'],old['random_plan_id'])
                    np.testing.assert_allclose(replay,full,rtol=1e-4,atol=2e-4)
                half=draw(job,task,guided,diff,y,.5,test['common']['backbone']['sha256'],old['random_plan_id'])
                te,emb=prior.co_embeddings(*ev[:2],[task,task],[full,half],ev[2],prior.Counter())
                np.testing.assert_allclose(te,np.broadcast_to(ref[mid],te.shape),atol=2e-5,rtol=0)
                metrics,clips={},{}
                show=j==0 and i<32
                for a,(m,f) in enumerate(zip(METHODS,[full,half])):
                    motion=prior.recover_from_ric_torch(torch.from_numpy(f*std+mean)).numpy()
                    met,_,_=edited_metrics(motion,item,cal)
                    met['matching']=float(np.linalg.norm(te[a]-emb[a]))
                    metrics[m]={k:met[k] for k in FIELDS}
                    if show:
                        clips[m]=motion.round(4).tolist()
                np.testing.assert_allclose(metrics['full']['matching'],old['metrics']['matching_score'],atol=2e-5,rtol=0)
                if show:
                    compact(base/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],gt=item['gt'].round(4).tolist(),metrics=metrics,motions=clips))
                row=dict(mid=mid,checkpoint=job['checkpoint'],input=task['input'],source=old['source'],noise=old['random_plan_id'],
                         metrics=metrics,embeddings=emb.tolist(),half_sha256=native.array_sha(half))
                compact(path,row)
                fresh+=1
            group[mid]=row
            done+=1
            eta=round((monotonic()-start)*(4608-done)/max(1,fresh))
            update(arch,status='running',done=done,total=4608,cell=name,eta_seconds=eta)
            if done%8==0 or done==1:
                print(prior.now().isoformat(),name,mid,f'{done}/4608 ETA {eta}s',flush=True)
            if j==0 and i==31:
                compact(base/'first32.json',report([group],plan['review_ids']))
        embeddings=np.stack([group[i]['embeddings'] for i in order])
        population={}
        for a,m in enumerate(METHODS):
            matching,ranks=dose.retrieval_scores(te_ref,embeddings[:,a],test['retrieval_groups'])
            population[m]=dict(FID=dose.fid_low_rank(gt,embeddings[:,a]),Matching=float(matching.mean()),R1=float((ranks==1).mean()))
        compact(root/'population.json',population)
        pops.append(population)
        groups.append({i:{'metrics':r['metrics']} for i,r in group.items()})
        summary=report(groups,plan['ids'])
        summary['generation']={m:{k:float(np.mean([r[m][k] for r in pops])) for k in population[m]} for m in METHODS}
        compact(base/('summary.json' if j==8 else 'latest.json'),summary)
        del guided,model,encoder,original
    update(arch,status='completed',done=done,total=4608,eta_seconds=0)
    with (OUT/'merge.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if all((OUT/a/'summary.json').exists() for a in ARCH):
            compact(OUT/'completion.json',dict(new_samples=9216,replay_checks=2,reports=[artifact(OUT/a/'summary.json') for a in ARCH]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare',*ARCH])
    action=p.parse_args().action
    if action=='prepare':
        prepare()
    else:
        plan=read(OUT/'plan.json')
        verify(plan['code'])
        verify(plan['predecessor'])
        gpu=ARCH.index(action)
        uuid=factorial.dev.GPU[gpu]
        assert os.environ['CUDA_VISIBLE_DEVICES']==uuid
        deadline=datetime.fromisoformat(plan['deadline'])
        try:
            wait_for_predecessor(action,plan,deadline)
            # Another user may have acquired the card since the predecessor completed.
            with open('/tmp/itm-b0-'+uuid+'.lock','a') as lock,torch.inference_mode():
                while prior.now()<deadline:
                    try:
                        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        sleep(15)
                        continue
                    active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()
                    if uuid not in active:
                        break
                    fcntl.flock(lock,fcntl.LOCK_UN)
                    update(action,status='waiting_gpu',done=0,total=4608)
                    sleep(20)
                else:
                    raise RuntimeError('Window ended before GPU available')
                run(action,plan,deadline)
        except Exception as exc:
            path=OUT/action/'progress.json'
            latest=read(path) if path.exists() else {}
            compact(path,dict(latest,status='stopped',error=repr(exc),updated=prior.now().isoformat()))
            raise
