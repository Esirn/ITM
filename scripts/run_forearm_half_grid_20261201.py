"""Bounded two-GPU replication of half-strength forearm guidance on archived pairs."""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
import torch

import run_forearm_conditional_mm_20261127 as mm
import run_forearm_guidance_dose_20261130 as dose
from run_forearm_guidance_dose_20261130 import artifact, compact, factorial, prior, read, verify

OUT = prior.OUT.parent/'forearm-half-grid-20261201-v1'
ARMS = ('full','half','full_feedback','half_feedback')
PROMPTS = ('straight','squat','conflict')


def prepare(deadline):
    if deadline.tzinfo is None:
        raise ValueError('Timezone required')
    old = read(factorial.archive.OUT/'plan.json')
    grid = read(verify(old['grid']))
    pilot = read(verify(grid['pilot_plan']))
    multi = read(mm.OUT/'plan.json')
    edits = read(factorial.edits.OUT/'plan.json')
    ids = old['ids']
    jobs = old['jobs']
    assert jobs == [pilot['job'],*grid['jobs']] and ids == grid['ids']
    assert multi['ids'] == ids[:32] and len(set(ids))==512
    assert {j['id'] for j in jobs} == {j['id'] for j in edits['jobs']} and len(edits['ids'])==32
    parts = []
    for n,job in enumerate(jobs):
        parts.append(dict(stage='test',key=job['id'],job=job,archive_index=n,draw=job['sampling_seed']))
    for job in multi['weights']:
        for draw in multi['draws'][3:]:
            parts.append(dict(stage='mm',key=f"{job['training_seed']}-{draw}",job=job,draw=draw))
    for job in edits['jobs']:
        for prompt in PROMPTS:
            parts.append(dict(stage='edit',key=job['id']+'-'+prompt,job=job,prompt=prompt,draw=job['sampling_seed']))
    plan = dict(ids=ids,review_ids=ids[:32],edit_ids=edits['ids'],parts=parts,deadline=deadline.isoformat(),
                counts=dict(test=4608,mm_new=672,edit=864),methods=list(ARMS),strength=.5,
                primary='half_feedback minus full_feedback: relative acceleration RMSE and Matching',
                test_plan=old['test'],full_grid=old['grid'],baseline=artifact(factorial.archive.OUT/'plan.json'),
                cache=pilot['cache'],calibration=old['calibration'],mm_plan=artifact(mm.OUT/'plan.json'),
                edit_plan=artifact(factorial.edits.OUT/'plan.json'),development=artifact(dose.OUT/'plan.json'),
                runner=artifact(Path(__file__)), formal_test_admitted=old['formal_test_admitted'])
    if (OUT/'plan.json').exists() and read(OUT/'plan.json')!=plan:
        raise ValueError('Frozen queue differs')
    compact(OUT/'plan.json',plan)


def ids_for(plan,stage):
    if stage=='test':
        return plan['ids']
    return plan['edit_ids'] if stage=='edit' else plan['review_ids']


def directory(part):
    return OUT/part['stage']/part['key']


def archive_record(part,idx,mid):
    job = part['job']
    if part['stage']=='edit':
        root = factorial.edits.OUT/job['id']
    elif part['stage']=='mm':
        root = mm.folder(job['training_seed'],part['draw'])
    else:
        n = part['archive_index']
        root = mm.pilot.OUT/str(idx%2) if n==0 else mm.grid.OUT/str((n-1)%2)/job['id']
    return read(root/'records'/(mid+'.json'))


def generate_one(part,task,text,item,full,noise,models,context,preview):
    model,diff,encoder,_ = models
    pub,norm,mean,std,cal,ev = context
    edit = part['stage']=='edit'
    mid = task['motion_id']
    y = prior.conditions(item,norm,task,text,'paired',encoder,'cuda:0')
    y.update(imu_scale=.5,joint_scale=.5)
    split = 'val' if edit else 'test'
    result,streams = prior.sample_addressed_ddpm(model,diff,y=y,lengths=y['lengths'],
                        case_ids=['publication-head-'+split+'-'+mid],sample_seed=part['draw'],
                        backbone_id=pub['common']['backbone']['sha256'])
    if streams[0]['random_plan_id']!=noise:
        raise ValueError(f'Noise mismatch: {split} {mid}')
    half = result[0,:,0].T.cpu().numpy().copy()
    fb = factorial.study.timing.bilateral.CommonDifferentialFeedback(item,cal,mean,std,'cuda:0')
    arms = dict(full=full,half=half,full_feedback=factorial.correct(full,fb),half_feedback=factorial.correct(half,fb))
    metrics,clips,te,emb = factorial.measure(arms,task,item,cal,ev,review=preview,knees=edit)
    if not np.isfinite(emb).all():
        raise ValueError('Non-finite embeddings')
    return half,metrics,clips,te,emb


def population(group,order,reference,retrieval):
    gt,text = reference
    embeddings = np.stack([group[i]['embeddings'] for i in order])
    answer = {}
    for j,method in enumerate(ARMS):
        value = embeddings[:,j]
        matching,ranks = dose.retrieval_scores(text,value,retrieval)
        np.testing.assert_allclose(matching,[group[i]['metrics'][method]['matching'] for i in order],atol=2e-5,rtol=0)
        answer[method] = dict(FID=dose.fid_low_rank(gt,value),Matching=float(matching.mean()),R1=float((ranks==1).mean()))
    return answer


def summarize_test(plan,test):
    parts = [p for p in plan['parts'] if p['stage']=='test']
    complete = [p for p in parts if (directory(p)/'population.json').exists()]
    if not complete:
        return
    ids = plan['ids']
    groups = [{i:read(directory(p)/'records'/(i+'.json'))['metrics'] for i in ids} for p in complete]
    report = factorial.study.summary(groups,ids,ARMS)
    pops = [read(directory(p)/'population.json') for p in complete]
    report['cells'] = [p['key'] for p in complete]
    report['generation'] = {m:{k:float(np.mean([r[m][k] for r in pops])) for k in pops[0][m]} for m in ARMS}
    report['complete'] = len(complete)==len(parts)
    compact(OUT/'test'/('summary.json' if report['complete'] else 'latest.json'),report)


def summarize_mm(plan,multi):
    result = {}
    allparts = {(p['job']['training_seed'],p['draw']):p for p in plan['parts'] if p['stage'] in ('mm','test')}
    for mid in multi['ids']:
        per_weight = []
        for weight in mm.WEIGHTS:
            rows = [read(directory(allparts[weight,draw])/'records'/(mid+'.json')) for draw in multi['draws']]
            assert len({r['noise'] for r in rows})==10
            embeds = np.array([r['embeddings'] for r in rows])
            vals = {}
            for j,m in enumerate(ARMS):
                e = embeds[:,j]
                vals[m] = dict(mm45=mm.pairwise_embedding_distance(e),mm9=float(np.mean(
                    [np.linalg.norm(e[a]-e[b]) for a,b in multi['official_pairs']])),
                    relative_accel_rmse=float(np.mean([r['metrics'][m]['relative_accel_rmse'] for r in rows])))
            per_weight.append(vals)
        result[mid] = {m:{k:float(np.mean([v[m][k] for v in per_weight])) for k in per_weight[0][m]} for m in ARMS}
    compact(OUT/'mm'/'summary.json',dict(n=32,draws=10,weights=3,source_means=result,
            means={m:{k:float(np.mean([v[m][k] for v in result.values()])) for k in result[mid][m]} for m in ARMS},
            half_minus_full={k:factorial.interval([v['half_feedback'][k]-v['full_feedback'][k] for v in result.values()])
                             for k in result[mid]['full']}))


def summarize_edits(plan):
    parts = [p for p in plan['parts'] if p['stage']=='edit']
    all_rows = {(p['job']['id'],p['prompt']):{i:read(directory(p)/'records'/(i+'.json'))['metrics']
                for i in plan['edit_ids']} for p in parts}
    jobs = sorted({j for j,_ in all_rows})
    contrasts = {}
    for name,a,b,field in [('squat_minus_straight_knee_deg','squat','straight','knee_p90_deg'),
                           ('conflict_minus_squat_wrist_m_s','conflict','squat','wrist_speed_m_s'),
                           ('conflict_minus_squat_knee_deg','conflict','squat','knee_p90_deg'),
                           ('conflict_minus_squat_accel_rmse','conflict','squat','relative_accel_rmse')]:
        def delta(mid,m):
            return np.mean([all_rows[j,a][mid][m][field]-all_rows[j,b][mid][m][field] for j in jobs])
        by_method = {m:np.array([delta(i,m) for i in plan['edit_ids']]) for m in ARMS}
        contrasts[name] = {m:factorial.interval(v) for m,v in by_method.items()}
        contrasts[name]['half_minus_full_feedback'] = factorial.interval(by_method['half_feedback']-by_method['full_feedback'])
    for prompt in PROMPTS:
        report = factorial.study.summary([all_rows[j,prompt] for j in jobs],plan['edit_ids'],ARMS)
        for method in ARMS:
            for field in ('knee_p90_deg','wrist_speed_m_s'):
                report['means'][method][field] = float(np.mean([g[i][method][field] for (j,p),g in all_rows.items()
                                                        if p==prompt for i in plan['edit_ids']]))
        compact(OUT/'edit'/prompt/'summary.json',report)
    compact(OUT/'edit'/'summary.json',dict(n=32,jobs=jobs,contrasts=contrasts))


def publish(part,plan,test,multi,reference):
    root = directory(part)
    with (OUT/'merge.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (root/'complete.json').exists() or not all((root/f'gpu{gpu}.done').exists() for gpu in (0,1)):
            return
        stage = part['stage']
        ids = ids_for(plan,stage)
        if stage=='test':
            group = {i:read(root/'records'/(i+'.json')) for i in ids}
            order = [r['motion_id'] for r in test['examples']]
            compact(root/'population.json',population(group,order,reference,test['retrieval_groups']))
            summarize_test(plan,test)
        if stage in ('mm','edit') and all(p==part or (directory(p)/'complete.json').exists()
                    for p in plan['parts'] if p['stage']==stage):
            if stage=='mm':
                summarize_mm(plan,multi)
            else:
                summarize_edits(plan)
        compact(root/'complete.json',dict(sources=len(ids),key=part['key']))


def run(plan,gpu):
    test = read(verify(plan['test_plan']))
    multi = read(verify(plan['mm_plan']))
    edit = read(verify(plan['edit_plan']))
    grid = read(verify(plan['full_grid']))
    pub,base,norm,mean,std,_,cal = prior.assets()
    assert base['calibration']==plan['calibration'] and pub['common']['backbone']==test['common']['backbone']
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    with np.load(verify(plan['cache'])) as z:
        texts = dict(zip(z['ids'].tolist(),z['text']))
    with np.load(verify(test['semantic_reference'])) as z:
        order = [e['motion_id'] for e in test['examples']]
        assert z['ids'].tolist()==order
        reference = z['gt'].copy(),z['text'].copy()
    text_ref = dict(zip(order,reference[1]))
    tasks = {e['motion_id']:e for e in test['examples']}
    val = {e['motion_id']:e for e in pub['examples']}
    assert len({e['source_group_id'] for e in tasks.values()})==512
    ev = factorial.evaluation(test,mean,std)
    assert pub['semantic_assets']==test['semantic_assets']
    models = None
    weight = None
    done = 0
    fresh = 0
    start = monotonic()
    total = sum(plan['counts'].values())//2
    deadline = datetime.fromisoformat(plan['deadline'])
    for part in plan['parts']:
        stage = part['stage']
        ids = ids_for(plan,stage)
        root = directory(part)
        job = part['job']
        if weight!=job['training_seed']:
            del models
            models = prior.load_model(pub,job,mean,std,'cuda:0')
            weight = job['training_seed']
        editing = stage=='edit'
        if editing:
            prompt = edit['prompts'][part['prompt']]
            text = models[0].encode_text([prompt['caption']])[0,0].cpu().numpy()
        for idx in range(gpu,len(ids),2):
            mid = ids[idx]
            task = dict(val[mid],**prompt) if editing else tasks[mid]
            path = root/'records'/(mid+'.json')
            old = archive_record(part,idx,mid)
            assert (old['mid'],old['checkpoint'],old['input'])==(mid,job['checkpoint'],task['input'])
            if stage=='test':
                assert old['noise']==grid['noise'][str(part['draw'])][mid]
            if path.exists():
                row = read(path)
                assert (row['noise'],row['input'],row['checkpoint'],row['key'])==(old['noise'],task['input'],job['checkpoint'],part['key'])
                verify(row['features'])
            else:
                if prior.now()>=deadline or shutil.disk_usage(OUT).free<800*1024**2:
                    raise RuntimeError('Window ended or less than 800 MiB available; receipts are resumable')
                item = prior.read_item(task)
                with np.load(verify(old['source'])) as z:
                    full = z['paired_'+part['prompt'] if editing else 'paired']
                preview = (idx<32 and job['training_seed']==20261012 and part['draw']==20261112)
                half,metrics,clips,te,emb = generate_one(part,task,text if editing else texts[mid],item,full,
                                                    old['noise'],models,(pub,norm,mean,std,cal,ev),preview)
                expected = old['metrics']['paired'][part['prompt']] if editing else old['metrics']['paired']
                for k in ('matching','relative_accel_rmse','jerk'):
                    np.testing.assert_allclose(metrics['full'][k],expected[k],rtol=2e-5,atol=2e-4)
                if not editing:
                    np.testing.assert_allclose(te,np.broadcast_to(text_ref[mid],te.shape),rtol=0,atol=2e-5)
                if preview:
                    view = OUT/'edit'/part['prompt'] if editing else OUT/'test'
                    compact(view/'review'/(mid+'.json'),dict(mid=mid,caption=task['caption'],gt=item['gt'].round(4).tolist(),metrics=metrics,motions=clips))
                fp = root/'features'/(mid+'.npz')
                fp.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(fp,half=half)
                compact(path,dict(mid=mid,input=task['input'],checkpoint=job['checkpoint'],noise=old['noise'],
                            key=part['key'],features=artifact(fp),archive=old['source'],metrics=metrics,embeddings=emb.tolist()))
                fresh+=1
            done+=1
            eta = round((monotonic()-start)*(total-done)/max(1,fresh))
            status = dict(done=done,total=total,stage=stage,job=part['key'],mid=mid,eta_seconds=eta,status='running',updated=prior.now().isoformat())
            compact(OUT/str(gpu)/'progress.json',status)
            if done%4==0 or done==1:
                print(status['updated'],stage,part['key'],mid,f'{done}/{total}, queue ETA {eta}s',flush=True)
            if stage=='test' and part==plan['parts'][0] and idx in (30,31):
                with (OUT/'preview.lock').open('a') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    subset = ids[:32]
                    if all((root/'records'/(i+'.json')).exists() for i in subset):
                        group = {i:read(root/'records'/(i+'.json'))['metrics'] for i in subset}
                        compact(OUT/'test'/'first32.json',factorial.study.summary([group],subset,ARMS))
        compact(root/f'gpu{gpu}.done',dict(done=len(ids)//2))
        publish(part,plan,test,multi,reference)
    compact(OUT/str(gpu)/'progress.json',dict(status,done=total,status='completed',eta_seconds=0))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=['prepare','0','1'])
    p.add_argument('--deadline',type=datetime.fromisoformat)
    args = p.parse_args()
    if args.action=='prepare':
        prepare(args.deadline)
    else:
        gpu = int(args.action)
        plan = read(OUT/'plan.json')
        verify(plan['runner'])
        assert os.environ['CUDA_VISIBLE_DEVICES']==factorial.dev.GPU[gpu]
        with open('/tmp/itm-b0-'+factorial.dev.GPU[gpu]+'.lock','a') as lock,torch.inference_mode():
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                run(plan,gpu)
            except Exception as exc:
                path = OUT/str(gpu)/'progress.json'
                compact(path,dict(read(path) if path.exists() else {},status='stopped',error=repr(exc),updated=prior.now().isoformat()))
                raise
