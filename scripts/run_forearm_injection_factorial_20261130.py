"""Source-paired 2x2 of learned IMU injection and an identical terminal corrector."""
import argparse
import fcntl
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import run_forearm_leg_edits_20261128 as edits
import test_forearm_terminal_schedule_20261129 as archive
from run_forearm_feedback_clock_20261130 import correct
from run_patent_forearm_overnight import artifact, compact, read, verify

study = archive.study
dev = study.dev
grid = archive.grid
OUT = archive.OUT.parent/'forearm-injection-factorial-20261130-v1'
ARMS = ('text','text_feedback','injected','injected_feedback')
PROMPTS = ('straight','squat')


def prepare():
    old = read(archive.OUT/'plan.json')
    parent = read(verify(old['grid']))
    edit = read(edits.OUT/'plan.json')
    ids = old['ids']
    assert len(set(ids)) == 512 and len(set(edit['ids'])) == 32
    plan = dict(ids=ids, review_ids=ids[:32], test_archive=artifact(archive.OUT/'plan.json'),
                injected_scores=artifact(grid.OUT/'summary.json'), feedback_scores=artifact(archive.OUT/'summary.json'),
                mdm_receipts=parent['noise_receipts'], edit_archive=artifact(edits.OUT/'plan.json'),
                source=artifact(Path(__file__)), corrector=artifact(Path(study.__file__).with_name('run_forearm_feedback_clock_20261130.py')),
                local_update=artifact(Path(study.__file__)), correction='limited7',primary='relative_accel_rmse',
                primary_contrast='injected_feedback minus text_feedback', methods=list(ARMS),prompts=list(PROMPTS))
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=plan:
        raise ValueError('Existing factorial protocol differs')
    compact(OUT/'plan.json',plan)


def evaluation(dataset,mean,std):
    evaluator,vec = dev.load_evaluator(dataset,torch.device('cpu'))
    means = [mean,std]+[np.load(verify(dataset['semantic_assets'][k])).astype(np.float32)
                         for k in ('evaluator_mean','evaluator_std')]
    return evaluator,vec,means


def measure(arms, task, item, cal, evaluation_bundle, review=False, knees=False):
    evaluator,vec,means = evaluation_bundle
    te,me = dev.co_embeddings(evaluator,vec,[task]*len(arms),list(arms.values()),means,dev.Counter())
    metrics,motions = {},{}
    for (arm,feat),matching in zip(arms.items(),np.linalg.norm(te-me,axis=1)):
        motion,values = study.timing.evaluate(feat,*means[:2],item,cal)
        values['matching'] = float(matching)
        if knees:
            values.update(edits.kinematics(motion))
        if review:
            motions[arm] = motion.round(4).tolist()
        metrics[arm] = values
    return metrics,motions,te,me


def interval(values):
    values=np.asarray(values,dtype=float)
    index=np.random.default_rng(20261130).integers(len(values),size=(5000,len(values)))
    return dict(mean=float(values.mean()),ci95=np.quantile(values[index].mean(1),[.025,.975]).tolist())


def interaction(groups,ids,field):
    deltas=[[g[i]['injected_feedback'][field]-g[i]['injected'][field]
             -g[i]['text_feedback'][field]+g[i]['text'][field] for i in ids] for g in groups]
    return interval(np.mean(deltas,axis=0))


def progress(directory, gpu, done, total, start):
    eta=round((monotonic()-start)*(total-done)/done)
    compact(directory/str(gpu)/'progress.json',dict(done=done,total=total,eta_seconds=eta,updated=dev.now().isoformat()))
    if done%30<3 or done==total:
        print(directory.name, f'{done}/{total} · ETA {eta}s',flush=True)


def ready(directory):
    for gpu in (0,1):
        path=directory/str(gpu)/'progress.json'
        if not path.exists(): return False
        status=read(path)
        if status['done']!=status['total']: return False
    return True


def run_test(plan,gpu,assets):
    root=OUT/'test'
    old=read(verify(plan['test_archive']))
    parent=read(verify(old['grid']))
    pilot=read(verify(parent['pilot_plan']))
    test=read(verify(old['test']))
    tasks={t['motion_id']:t for t in test['examples']}
    assert len({t['source_group_id'] for t in tasks.values()})==512
    _,base,_,mean,std,_,cal=assets
    assert base['calibration']==old['calibration']
    ev=evaluation(test,mean,std)
    refs={}
    for entry in plan['mdm_receipts']:
        for row in read(verify(entry))['rows']:
            mid,draw=row['motion_id'],row['sampling_seed']
            assert row['arm']=='MDM' and row['training_seed'] is None
            assert row['input']==tasks[mid]['input'] and row['text_embedding_sha256']==pilot['references'][mid]['text_embedding_sha256']
            assert row['random_plan_id']==parent['noise'][str(draw)][mid] and (draw,mid) not in refs
            refs[draw,mid]=row
    assert len(refs)==1536
    with np.load(verify(test['semantic_reference'])) as z:
        reference=dict(zip(z['ids'].tolist(),z['text']))
    draws=sorted({d for d,_ in refs})
    done=0
    start=monotonic()
    for idx in range(gpu,512,2):
        mid=old['ids'][idx]
        task=tasks[mid]
        item=dev.read_item(task)
        fb=study.timing.bilateral.CommonDifferentialFeedback(item,cal,mean,std,'cuda:0')
        for draw in draws:
            row=refs[draw,mid]
            folder=root/str(draw)
            path=folder/'records'/(mid+'.json')
            if not path.exists():
                with np.load(verify(row['source'])) as z:
                    raw=z['normalized_humanml263'][0,:,0].T.copy()
                review=draw==draws[0] and idx<32
                arms=dict(text=raw,text_feedback=correct(raw,fb))
                metrics,motions,te,me=measure(arms,task,item,cal,ev,review)
                np.testing.assert_allclose(te,np.broadcast_to(reference[mid],te.shape),atol=2e-5,rtol=0)
                np.testing.assert_allclose(metrics['text']['matching'],row['metrics']['matching_score'],atol=2e-5,rtol=0)
                if review:
                    historical=grid.pilot.OUT/str(idx%2)/'records'/(mid+'.json')
                    pair=read(historical)
                    assert pair['noise']==row['random_plan_id'] and pair['input']==row['input']
                    with np.load(verify(pair['source'])) as z:
                        raw=z['paired']
                    injected,clips,_,_=measure(dict(injected=raw,injected_feedback=correct(raw,fb)),task,item,cal,ev,True)
                    frozen=read(archive.OUT/old['review_job']/'records'/(mid+'.json'))
                    for field in dev.first.FIELDS:
                        np.testing.assert_allclose(injected['injected_feedback'][field],frozen['metrics']['limited7'][field],atol=2e-4,rtol=1e-5)
                    compact(root/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],gt=item['gt'].round(4).tolist(),
                            motions={**motions,**clips},metrics={**metrics,**injected}))
                embeddings=folder/'embeddings'/(mid+'.npy')
                embeddings.parent.mkdir(exist_ok=True,parents=True)
                np.save(embeddings,me)
                compact(path,dict(mid=mid,draw=draw,noise=row['random_plan_id'],input=row['input'],source=row['source'],metrics=metrics))
            else:
                cached=read(path)
                assert (cached['mid'],cached['input'],cached['source'],cached['noise'])==(mid,row['input'],row['source'],row['random_plan_id'])
            done+=1
        progress(root,gpu,done,768,start)
    with open(root/'merge.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if ready(root) and not (root/'summary.json').exists():
            finish_test(root,old,test,draws,plan)


def finish_test(root,old,test,draws,plan):
    ids=old['ids']
    jobs=old['jobs']
    with np.load(verify(test['semantic_reference'])) as z:
        np.testing.assert_array_equal(z['ids'],[t['motion_id'] for t in test['examples']])
        gt,text=z['gt'],z['text']
    populations=[]
    for draw in draws:
        embeddings=np.stack([np.load(root/str(draw)/'embeddings'/(t['motion_id']+'.npy')) for t in test['examples']])
        pop={}
        for n,arm in enumerate(ARMS[:2]):
            emb=embeddings[:,n]
            match,rank=grid.pilot.retrieval_scores(text,emb,test['retrieval_groups'])
            pop[arm]=dict(FID=grid.pilot.fid_low_rank(gt,emb),Matching=float(match.mean()),R1=float((rank<=1).mean()))
        populations.append(pop)
    groups=[]
    for n,j in enumerate(jobs):
        group={}
        for idx,mid in enumerate(ids):
            prior=grid.pilot.OUT/str(idx%2) if n==0 else grid.OUT/str((n-1)%2)/j['id']
            inj=read(prior/'records'/(mid+'.json'))
            end=read(archive.OUT/j['id']/'records'/(mid+'.json'))
            base=read(root/str(j['sampling_seed'])/'records'/(mid+'.json'))
            assert inj['input']==end['input']==base['input'] and inj['noise']==end['noise']==base['noise']
            assert inj['checkpoint']==j['checkpoint'] and end['job']==j['id'] and inj['mid']==end['mid']==mid
            assert end['source']==inj['source']
            group[mid]=dict(**base['metrics'],injected=inj['metrics']['paired'],injected_feedback=end['metrics']['limited7'])
        groups.append(group)
    result=study.summary(groups,ids,ARMS)
    result['interaction']={k:interaction(groups,ids,k) for k in dev.first.FIELDS}
    generation={m:{k:float(np.mean([s[m][k] for s in populations])) for k in ('FID','Matching','R1')} for m in ARMS[:2]}
    for m,key,branch,r1 in [('injected','injected_scores','paired','R@1'),('injected_feedback','feedback_scores','limited7','R1')]:
        g=read(verify(plan[key]))['generation'][branch]
        generation[m]=dict(FID=g['FID'],Matching=g['Matching'],R1=g[r1])
    result.update(generation=generation,text_populations=populations,unique_outputs=dict(text=1536,text_feedback=1536,injected=4608,injected_feedback=4608))
    compact(root/'summary.json',result)


def run_edits(plan,gpu,assets):
    source=read(verify(plan['edit_archive']))
    ids=source['ids']
    pub,_,_,mean,std,_,cal=assets
    tasks={e['motion_id']:e for e in pub['examples']}
    ev=evaluation(pub,mean,std)
    root=OUT/'edit'
    done=0
    start=monotonic()
    for mid in ids[gpu::2]:
        item=dev.read_item(tasks[mid])
        fb=study.timing.bilateral.CommonDifferentialFeedback(item,cal,mean,std,'cuda:0')
        for job in source['jobs']:
            key=job['id']
            row=read(edits.OUT/key/'records'/(mid+'.json'))
            assert row['input']==tasks[mid]['input'] and row['mid']==mid and row['checkpoint']==job['checkpoint']
            record=root/key/(mid+'.json')
            if not record.exists():
                results={}
                with np.load(verify(row['source'])) as z:
                    for prompt in PROMPTS:
                        task=dict(tasks[mid],**source['prompts'][prompt])
                        raw,inj=z['off_'+prompt],z['paired_'+prompt]
                        arms=dict(text=raw,text_feedback=correct(raw,fb),injected=inj,injected_feedback=correct(inj,fb))
                        review=job['training_seed']==20261012 and job['sampling_seed']==20261112
                        metrics,motions,_,_=measure(arms,task,item,cal,ev,review,knees=True)
                        for m,old in [('text','off'),('injected','paired')]:
                            for field in ('matching','left_rmse','right_rmse','knee_p90_deg'):
                                np.testing.assert_allclose(metrics[m][field],row['metrics'][old][prompt][field],rtol=1e-5,atol=2e-4)
                        results[prompt]=metrics
                        if review:
                            compact(root/prompt/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],gt=item['gt'].round(4).tolist(),
                                    metrics=metrics,motions=motions))
                compact(record,dict(mid=mid,job=key,noise=row['noise'],source=row['source'],metrics=results))
            done+=1
        for prompt in PROMPTS:
            progress(root/prompt,gpu,done,144,start)
    with open(root/'merge.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not all(ready(root/p) for p in PROMPTS):
            return
        groups=[{i:read(root/j['id']/(i+'.json'))['metrics'] for i in ids} for j in source['jobs']]
        response={}
        for m in ARMS:
            response[m]=interval([np.mean([g[i]['squat'][m]['knee_p90_deg']-g[i]['straight'][m]['knee_p90_deg']
                                           for g in groups]) for i in ids])
        for prompt in PROMPTS:
            report=study.summary([{i:g[i][prompt] for i in ids} for g in groups],ids,ARMS)
            for m in ARMS:
                report['means'][m]['knee_p90_deg']=float(np.mean([g[i][prompt][m]['knee_p90_deg'] for i in ids for g in groups]))
            report['squat_minus_straight_deg']=response
            compact(root/prompt/'summary.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('plan','0','1'))
    action=p.parse_args().action
    if action=='plan':
        prepare()
    else:
        gpu=int(action)
        assert os.environ['CUDA_VISIBLE_DEVICES']==dev.GPU[gpu]
        torch.set_num_threads(2)
        plan=read(OUT/'plan.json')
        for k in ('source','corrector','local_update'): verify(plan[k])
        with open('/tmp/itm-b0-'+dev.GPU[gpu]+'.lock','a') as lock,torch.inference_mode():
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assets=dev.assets()
            run_test(plan,gpu,assets)
            run_edits(plan,gpu,assets)
