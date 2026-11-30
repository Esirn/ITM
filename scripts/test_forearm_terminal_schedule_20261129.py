"""Replicate the fixed terminal schedules on the complete source-separated test grid."""
import argparse
import fcntl
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import run_forearm_schedule_ablation_20261129 as study
import run_test_forearm_seed_grid_20261127 as grid
from run_patent_forearm_overnight import artifact, compact, read, verify

dev = study.dev
OUT = study.OUT.parent/'patent-forearm-terminal-test-20261129-v1'
ARMS = study.METHODS['terminal']


def prepare():
    previous=read(grid.OUT/'plan.json')
    first=read(verify(previous['pilot_plan']))
    test=read(verify(first['test']))
    jobs=[first['job'],*previous['jobs']]
    assert len(jobs)==9 and len(set(previous['ids']))==len({t['source_group_id'] for t in test['examples']})==512
    plan=dict(ids=previous['ids'],review_ids=previous['ids'][:32],jobs=jobs,review_job=first['job']['id'],
              methods=list(ARMS),source=artifact(Path(__file__)),implementation=artifact(Path(study.__file__)),
              grid=artifact(grid.OUT/'plan.json'),development=artifact(study.OUT/'terminal/summary.json'),
              formal_test_admitted=first['formal_test_admitted'],test=first['test'],calibration=first['calibration'])
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=plan:
        raise ValueError('Test protocol changed')
    compact(OUT/'plan.json',plan)


def finish(plan,test):
    with open(OUT/'merge.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for gpu in (0,1):
            path=OUT/str(gpu)/'progress.json'
            if not path.exists() or read(path)['done']!=2304:
                return
        ids=plan['ids']
        examples=test['examples']
        with np.load(verify(test['semantic_reference'])) as ref:
            np.testing.assert_array_equal(ref['ids'],[r['motion_id'] for r in examples])
            text,gt=ref['text'],ref['gt']
        groups,populations=[],[]
        for j in plan['jobs']:
            folder=OUT/j['id']
            groups.append({i:read(folder/'records'/(i+'.json'))['metrics'] for i in ids})
            embeddings=np.stack([np.load(folder/'embeddings'/(r['motion_id']+'.npy')) for r in examples])
            pop={}
            for n,arm in enumerate(ARMS):
                z=embeddings[:,n]
                match,ranks=grid.pilot.retrieval_scores(text,z,test['retrieval_groups'])
                pop[arm]=dict(FID=grid.pilot.fid_low_rank(gt,z),Matching=float(match.mean()),R1=float((ranks<=1).mean()))
            compact(folder/'generation.json',pop)
            populations.append(pop)
        result=study.summary(groups,ids,ARMS)
        result['generation']={arm:{key:float(np.mean([p[arm][key] for p in populations]))
                                  for key in ('FID','Matching','R1')} for arm in ARMS}
        compact(OUT/'summary.json',result)


def run(gpu):
    plan=read(OUT/'plan.json')
    verify(plan['source']);verify(plan['implementation'])
    parent=read(verify(plan['grid']))
    test=read(verify(plan['test']))
    tasks={t['motion_id']:t for t in test['examples']}
    _,base,_,mean,std,_,cal=dev.assets()
    assert base['calibration']==plan['calibration']
    evaluator,vec=dev.load_evaluator(test,torch.device('cpu'))
    means=[mean,std]+[np.load(verify(test['semantic_assets'][k])).astype(np.float32) for k in ('evaluator_mean','evaluator_std')]
    with np.load(verify(test['semantic_reference'])) as ref:
        text_reference=dict(zip(ref['ids'].tolist(),ref['text']))
    start=monotonic()
    done=0
    for idx in range(gpu,512,2):
        mid=plan['ids'][idx]
        task=tasks[mid]
        item=dev.read_item(task)
        fb=study.timing.bilateral.CommonDifferentialFeedback(item,cal,mean,std,'cuda:0')
        for n,job in enumerate(plan['jobs']):
            key=job['id']
            folder=OUT/key
            source_dir=grid.pilot.OUT/str(idx%2) if n==0 else grid.OUT/str((n-1)%2)/key
            rec=read(source_dir/'records'/(mid+'.json'))
            noise=parent['noise'][str(job['sampling_seed'])][mid]
            assert (rec['mid'],rec['input'],rec['checkpoint'],rec['noise'])==(mid,task['input'],job['checkpoint'],noise)
            path=folder/'records'/(mid+'.json')
            embfile=folder/'embeddings'/(mid+'.npy')
            if not path.exists():
                with np.load(verify(rec['source'])) as z:
                    raw=z['paired']
                state=torch.from_numpy(raw.T.copy())[None,:,None].cuda()
                fb.trace.clear()
                full=limited=fb(state,0)
                features={'post1':study.features(full)}
                for iteration in range(2,8):
                    full=fb(full,0)
                    limited=study.retain_local(limited,fb(limited,0),fb.sites[0])
                    if iteration==3:
                        features['post3']=study.features(full)
                features.update(post7=study.features(full),limited7=study.features(limited))
                te,me=dev.co_embeddings(evaluator,vec,[task]*4,[features[a] for a in ARMS],means,dev.Counter())
                np.testing.assert_allclose(te,np.broadcast_to(text_reference[mid],te.shape),rtol=0,atol=2e-5)
                metrics,motions={},{}
                review=n==0 and idx<32
                for k,arm in enumerate(ARMS):
                    motion,values=study.timing.evaluate(features[arm],mean,std,item,cal)
                    values['matching']=float(np.linalg.norm(te[k]-me[k]))
                    metrics[arm]=values
                    if review:
                        motions[arm]=motion.round(4).tolist()
                for k in ('contact_coverage','contact_speed_m_s','penetration_m'):
                    assert metrics['post1'][k]==metrics['limited7'][k]
                embfile.parent.mkdir(parents=True,exist_ok=True)
                np.save(embfile,me)
                if review:
                    compact(OUT/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],gt=item['gt'].round(4).tolist(),
                            motions=motions,metrics=metrics))
                compact(path,dict(mid=mid,job=key,noise=noise,input=task['input'],source=rec['source'],metrics=metrics))
            else:
                r=read(path)
                assert (r['mid'],r['job'],r['noise'],r['input'],r['source'])==(mid,key,noise,task['input'],rec['source'])
                assert embfile.exists()
            done+=1
        eta=round((monotonic()-start)*(2304-done)/done)
        compact(OUT/str(gpu)/'progress.json',dict(done=done,total=2304,eta_seconds=eta,mid=mid,updated=dev.now().isoformat()))
        print(f'{done}/2304 · {mid} · ETA {eta}s',flush=True)
    finish(plan,test)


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
