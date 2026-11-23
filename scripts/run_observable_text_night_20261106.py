#!/usr/bin/env python3
"""Frozen inference comparisons, admitted by time rather than quality."""
import argparse,fcntl,hashlib,json,os,shutil,signal,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from itm.models.mdm_correction import ROOT,read,verify,artifact,array_sha
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from baseline_test_common_20261102 import unique_artifacts,summarize,source_effects
from observable_text_night_common_20261106 import PROTOCOL,RUN,OUT,MODES,signature
SEEDS=(20261012,20261013,20261014);DRAWS=(20261112,20261113,20261114)
STOP='2026-11-06T01:55:56+00:00'
INITIAL=ROOT/'outputs/itm_rework/analysis/inertial-feedback-probe-20261105-v1'
REPEAT=ROOT/'outputs/itm_rework/analysis/inertial-feedback-replication-20261105-v1'


def prepare():
    assert not any(p.exists() for p in (PROTOCOL,RUN,OUT))
    assert read(REPEAT/'completion_delivery.json')['status']=='completed'
    assert read(REPEAT/'audit_all_9_cells.json')['status']=='passed'
    base=read(ROOT/'docs/itm_rework/protocol/inertial_feedback_probe_20261105_v1/plan.json')
    sites=read(ROOT/'docs/itm_rework/protocol/transpose_sites_experiments_20261104_v2/plan.json')
    edits=read(ROOT/'docs/itm_rework/protocol/publication_text_edits_20261020_v1/plan.json')
    mm=read(ROOT/'docs/itm_rework/protocol/publication_multimodality_20261019_v1/plan.json')
    with np.load(verify(base['text_cache'])) as z:cache=dict(zip(z['ids'].tolist(),z['text'].copy()))
    native={e['motion_id']:dict(e,task_id=e['motion_id'],main=True,text_cache_key=e['motion_id'],text_condition_key=array_sha(cache[e['motion_id']])) for e in sites['examples']}
    full=list(native.values());probe=[dict(native[e['motion_id']],main=e['motion_id'] in base['main_ids']) for e in base['examples']]
    edit_tasks=[]
    for e in edits['examples']:
        for p in edits['prompts']:
            t=dict(native[e['motion_id']],task_id=e['motion_id']+'__'+p['variant'],variant=p['variant'],caption=p['caption'],tokens=p['tokens'],caption_length=p['caption_length'],text_cache_key=p['original_motion_id'],text_condition_key=array_sha(cache[p['original_motion_id']]),prompt_annotation=p['annotation'],compatibility_selection='Existing20261020 quiet-head selection; human semantic compatibility not certified')
            edit_tasks.append(t)
    # Construct input-side contradiction using translational acceleration after
    # subtracting the fixed orientation/lever contribution, never model outputs.
    from imu_observation_metrics_20261103_v3 import reconstruct_acceleration,PRIMARY_OPERATOR
    cal=read(verify(base['calibration']));eligible=[]
    for t in full:
        with np.load(verify(t['input'])) as z:
            b,v=reconstruct_acceleration(np.zeros((len(z['timestamps']),3)),z['orientation'][:,4],z['timestamps'],cal['lever_m'][4],PRIMARY_OPERATOR)
            n=np.linalg.norm(z['acceleration'][:,4]-b,axis=-1);fraction=float(np.mean(n[v]>3*cal['thresholds_m_s2'][4]))
        if fraction>=.25:eligible.append(dict(motion_id=t['motion_id'],fraction=fraction,source_group_id=t['source_group_id']))
    eligible.sort(key=lambda e:hashlib.sha256(('observable-text-conflict-20261106:'+e['source_group_id']).encode()).hexdigest())
    assert len(eligible)>=8
    conflict=[];static='a person stands completely still and does not move at all.'
    toks=['a/DET','person/NOUN','stand/VERB','completely/ADV','still/ADV','and/CCONJ','do/AUX','not/PART','move/VERB','at/ADP','all/PRON']
    toks=['sos/OTHER']+toks+['eos/OTHER'];length=len(toks);toks+=['unk/OTHER']*(22-length)
    for e in eligible[:8]:
        t=native[e['motion_id']];conflict.append(dict(t,task_id=t['motion_id']+'__source',variant='source_caption'))
        conflict.append(dict(t,task_id=t['motion_id']+'__still',variant='constructed_still',caption=static,tokens=toks,caption_length=length,text_cache_key=None,text_condition_key=hashlib.sha256((base['common']['backbone']['sha256']+'|single-caption-encode_text|'+static).encode()).hexdigest(),token_provenance='Manual lemma/POS tags disclosed; not native annotation',input_selection=e))
    models={str(s):next(m for m in mm['models'] if m['arm']=='controlnet' and m['training_seed']==s) for s in SEEDS}
    plan={k:base[k] for k in ('dataset','calibration','common','semantic_assets','mdm_root','text_cache','preferred_gpu_uuid','settings','protected_material')}
    plan.update(version='observable-text-night-20261106-v1',examples=sites['examples'],native_by_id=native,model_by_seed=models,
        main_ids=base['main_ids'],preview_ids=base['preview_ids'],stop_utc=STOP,stop_local='2026-11-06 09:55:56 UTC+8',noise_ids={},
        budget=dict(memory_bytes=8*1024**3,minimum_free_bytes=15*1024**3,maximum_output_bytes=8*1024**3,training_updates=0,first_failure_stop=True,automatic_retry=False,optional_seconds_per_fresh_prediction=12,optional_overhead_seconds=180,final_reserve_seconds=180),
        notes=['Development val only. No512test, training, paper edits or parameter selection.',
        'Strong conditional-text CFG I+2.5(TI-I), M1 fixed seven steps. M1-double and M1+M2 have two observation operations per selected step.',
        'M2 uses the same-state cached IMU-only clean prediction as a per-frame measurement-error envelope. It is a heuristic, not a semantic conflict classifier or full-IMU guarantee.',
        'Compatible edits reuse the pre-existing8 quiet-head inputs and3 native captions; edited targets have no pairedGT. No GTbody/contact errors or FID/Rprecision for edits/conflict.',
        'Constructed contradiction:8 source-hash-selected inputs with head translational acceleration >3train-tolerance in >=25%validframes, paired with stillness text; selection uses no generated outputs.',
        'Fixed full157, small32 and edited/conflict groups are separate. Only completed matched groups aggregate; all failures and time-skipped jobs remain visible.'])
    registry={};deps=base['expected_artifacts']+[artifact(REPEAT/'completion_delivery.json'),artifact(REPEAT/'audit_all_9_cells.json')]
    source_passes={}
    for s in SEEDS:
        for d in DRAWS:
            strong_path=ROOT/f'outputs/itm_rework/analysis/overnight-control-20261104-v3/passes/conditional_text_cfg-{s}-{d}.json'
            mp=(INITIAL if (s,d)==(SEEDS[0],DRAWS[0]) else REPEAT/f'{s}-{d}')/'passes/feedback_translation.json'
            pp=read(strong_path);plan['noise_ids'][f'{s}-{d}']={r['motion_id']:r['random_plan_id'] for r in pp['rows']}
            for mode,path,rows in [('strong',strong_path,pp['rows']),('m1',mp,read(mp)['rows'])]:
                source_passes[(s,d,mode)]=rows;deps.append(artifact(path))
                for r in rows:
                    mid=r['motion_id'];assert r['checkpoint']==models[str(s)]['checkpoint']
                    row={k:r[k] for k in ['motion_id','source','training_seed','sampling_seed','checkpoint','random_plan_id']}
                    row.update(arm=mode,task_id=mid,feedback_trace=r.get('feedback_trace',[]),metrics={},text_embedding_sha256=array_sha(cache[mid]),reused=True)
                    key=signature(plan,s,d,native[mid],mode);row['registry_key']=key;registry[key]=row;deps.append(row['source'])
    jobs=[]
    def add(name,scope,s,d,tasks,arms,optional=False,parity=False):
        j=dict(id=name,scope=scope,training_seed=s,sampling_seed=d,tasks=tasks,arms=list(arms),optional=optional,parity=[])
        if parity:
            for mode in ('strong','m1'):
                for mid in ('001539','012696'):
                    row=next(r for r in source_passes[s,d,mode] if r['motion_id']==mid)
                    j['parity'].append(dict(mode=mode,motion_id=mid,source=row['source']))
        jobs.append(j)
    add('probe-20261012-20261112','probe',SEEDS[0],DRAWS[0],probe,MODES,parity=True)
    for s in SEEDS:
        add(f'full-m1-{s}-{DRAWS[0]}','full',s,DRAWS[0],full,('strong','m1'),parity=s!=SEEDS[0])
        add(f'full-new-{s}-{DRAWS[0]}','full',s,DRAWS[0],full,('strong','m1_double','m2','m1_m2'))
    for d in DRAWS:
        for s in SEEDS:add(f'edit-{s}-{d}','edit',s,d,edit_tasks,('strong','m1','m2','m1_m2'))
    add('conflict-20261012-20261112','conflict',SEEDS[0],DRAWS[0],conflict,('strong','m1','m2','m1_m2'))
    for d in DRAWS[1:]:
        for s in SEEDS:add(f'full-repeat-{s}-{d}','full',s,d,full,('strong','m1','m1_m2'),True)
    for d in DRAWS[1:]:
        for s in SEEDS:add(f'small-repeat-{s}-{d}','small',s,d,probe,MODES,True)
    gt=Path(read(ROOT/'outputs/itm_rework/analysis/overnight-control-20261104-v3/passes/conditional_text_cfg-20261012-20261112.json')['embeddings']['path'])
    plan.update(jobs=jobs,GT_embeddings=artifact(gt),conflict_selection=dict(eligible=eligible,selected=eligible[:8]))
    sources=[Path(__file__),ROOT/'scripts/observable_text_night_common_20261106.py',ROOT/'scripts/observable_text_night_worker_20261106.py',ROOT/'src/itm/models/observable_text_feedback_20261106.py',ROOT/'tests/test_observable_text_feedback_20261106.py',ROOT/'scripts/check_observable_text_night_20261106.cjs']
    sources+=list((ROOT/'src/itm/demo/static').glob('observable-text-night*20261106*'))
    deps += [artifact(p) for p in sources]+[plan['GT_embeddings']]+[m['checkpoint'] for m in models.values()]+[e['input'] for e in full]
    plan['expected_artifacts']=unique_artifacts(deps)
    for a in plan['expected_artifacts']:verify(a)
    PROTOCOL.mkdir(parents=True);OUT.mkdir(parents=True)
    write(PROTOCOL/'plan.json',plan);compact(PROTOCOL/'registry_seed.json',registry)
    for t in full:
        src=ROOT/'outputs/itm_rework/analysis/transpose-sites-paper-edit-20261104-v3/inputs'/(t['motion_id']+'.json')
        dst=OUT/'inputs'/src.name;dst.parent.mkdir(exist_ok=True);os.link(src,dst)
    for j in jobs:
        write(OUT/j['id']/'live.json',dict(status='prepared',phase='prepared',scope=j['scope'],training_seed=j['training_seed'],sampling_seed=j['sampling_seed'],examples=j['tasks'],main_ids=[t['task_id'] for t in j['tasks'] if t.get('main',True)],preview_ids=[t['task_id'] for t in j['tasks'] if not t.get('main',True)],arms=j['arms'],completed_arms=[],summary=[],effects={},progress=None,notes=plan['notes']))
    write(OUT/'live.json',dict(status='prepared',phase='prepared',jobs=[{k:j[k] for k in ['id','scope','training_seed','sampling_seed','arms','optional']} for j in jobs],completed_jobs=[],skipped_jobs=[],active_job=None,aggregates=[],stop_local=plan['stop_local'],notes=plan['notes']))
    print(json.dumps(dict(status='prepared',jobs=len(jobs),reusable_predictions=len(registry),stop=STOP)),flush=True)


def aggregate():
    plan=read(PROTOCOL/'plan.json');live=read(OUT/'live.json');done=set(live['completed_jobs']);groups=[]
    # Exact matched cells, never a pooled mixture of methods/populations.
    definitions=[('probe32','probe',MODES),('full157_all_methods','full',MODES),('full157_primary','full',('strong','m1','m1_m2')),('small32_repeated','small',MODES),('compatible_edits','edit',('strong','m1','m2','m1_m2')),('constructed_conflict','conflict',('strong','m1','m2','m1_m2'))]
    for name,scope,arms in definitions:
        cells={}
        for j in plan['jobs']:
            if j['id'] not in done or j['scope']!=scope:continue
            cell=cells.setdefault((j['training_seed'],j['sampling_seed']),{})
            for a in j['arms']:
                if a in arms:cell[a]=read(OUT/j['id']/'passes'/(a+'.json'))
        cells={k:v for k,v in cells.items() if all(a in v for a in arms)}
        if not cells:continue
        rows=[]
        for v in cells.values():
            for a in arms:
                rows.extend(r for r in v[a]['rows'] if scope not in ('probe','small') or r['motion_id'] in plan['main_ids'])
        summary=summarize(rows)
        for g in summary:
            vals=[v[g['arm']]['FID_fullbody'] for v in cells.values() if v[g['arm']]['FID_fullbody'] is not None]
            g['FID_fullbody']=float(np.mean(vals)) if vals else None
        keys=['head_acceleration_RMSE_m_s2','matching_score','jerk_absolute_m_s3','observed_relative_jerk_mean_m_s3','GT_contact_horizontal_speed_proxy_m_s']
        contrasts=[(a,'strong') for a in arms if a!='strong']+([('m1_m2','m1_double')] if 'm1_double' in arms else [])
        groups.append(dict(name=name,cells=len(cells),cell_ids=[list(k) for k in cells],sources=len({r['motion_id'] for r in rows}),summary=summary,effects=source_effects(rows,contrasts,keys)))
    live['aggregates']=groups;write(OUT/'live.json',live);compact(OUT/'results.json',dict(status=live['status'],aggregates=groups,notes=plan['notes']))


def execute():
    from itm_contended_gpu_preflight import preflight_gpu
    assert not RUN.exists();RUN.mkdir(parents=True);plan=read(PROTOCOL/'plan.json');start=time.monotonic()
    remaining=(datetime.fromisoformat(plan['stop_utc'])-datetime.now(timezone.utc)).total_seconds();assert remaining>0
    deadline=start+remaining
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    registry=read(PROTOCOL/'registry_seed.json')
    def protect():
        for a in plan['expected_artifacts']:verify(a)
        for p,h in plan['protected_material'].items():assert artifact(ROOT/p)['sha256']==h,p
        assert shutil.disk_usage(ROOT).free>=plan['budget']['minimum_free_bytes'],'Free disk reserve'
        assert sum(p.stat().st_size for d in (RUN,OUT) for p in d.rglob('*') if p.is_file())<=plan['budget']['maximum_output_bytes'],'Output cap'
    def publish(status,phase,job=None):
        live=read(OUT/'live.json');live.update(status=status,phase=phase,active_job=job);write(OUT/'live.json',live)
        write(RUN/'queue_status.json',dict(status=status,phase=phase,active_job=job,elapsed_seconds=time.monotonic()-start,stop_utc=STOP))
    active=None
    try:
        protect()
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=RUN/'preflight')
            write(RUN/'execution.json',dict(plan=artifact(PROTOCOL/'plan.json'),started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),deadline_monotonic=deadline))
            for job in plan['jobs']:
                active=job['id'];fresh=sum(signature(plan,job['training_seed'],job['sampling_seed'],t,a) not in registry for a in job['arms'] for t in job['tasks'])
                estimate=12*(fresh+len(job['parity']))+180;available=deadline-time.monotonic()-180
                if estimate>available:
                    live=read(OUT/'live.json');live['skipped_jobs'].append(dict(id=active,reason='time_budget_admission',fresh=fresh,estimated_seconds=estimate,remaining_seconds=available));write(OUT/'live.json',live)
                    sub=read(OUT/active/'live.json');sub.update(status='budget_skipped',phase='budget_skipped');write(OUT/active/'live.json',sub)
                    continue
                protect();(RUN/active).mkdir();snapshot=RUN/active/'registry_in.json'
                # Freeze only entries requested by this exact job.
                keys={signature(plan,job['training_seed'],job['sampling_seed'],t,a) for a in job['arms'] for t in job['tasks']}
                compact(snapshot,{k:registry[k] for k in keys if k in registry})
                limit=min(deadline,time.monotonic()+max(1800,20*(fresh+len(job['parity']))+600))
                write(RUN/active/'context.json',dict(registry_snapshot=artifact(snapshot),deadline_monotonic=limit,maximum_denoiser_calls=1000*(fresh+len(job['parity'])),fresh_predictions=fresh))
                publish('running','sampling_and_analysis',active)
                with (RUN/(active+'.log')).open('x') as log:
                    cmd=[sys.executable,str(ROOT/'scripts/observable_text_night_worker_20261106.py'),'--job',active]
                    proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    write(RUN/active/'process.json',dict(pid=proc.pid,command=cmd))
                    try:
                        code=proc.wait(timeout=max(1,limit-time.monotonic()))
                        if code:raise RuntimeError(active+' worker failed: '+str(RUN/(active+'.log')))
                    except BaseException:
                        try:os.killpg(proc.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                        proc.wait();raise
                for entry in read(RUN/active/'registry_emitted.json')['entries']:registry[entry['key']]=entry['row']
                compact(RUN/'registry_current.json',registry)
                sub=read(OUT/active/'live.json');assert len(sub['completed_arms'])==len(job['arms']);sub.update(status='completed',phase='completed');write(OUT/active/'live.json',sub)
                live=read(OUT/'live.json');live['completed_jobs'].append(active);write(OUT/'live.json',live);aggregate();protect()
            live=read(OUT/'live.json');status='budget_stopped' if live['skipped_jobs'] else 'completed';publish(status,status);aggregate()
            result=dict(status=status,completed_jobs=live['completed_jobs'],skipped_jobs=live['skipped_jobs'],training_updates=0,elapsed_seconds=time.monotonic()-start,stop_utc=STOP)
            write(OUT/'completion_delivery.json',result);write(RUN/'queue_status.json',result)
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));write(RUN/'queue_status.json',dict(status='failed',active_job=active,failure=failure))
        live=read(OUT/'live.json');live.update(status='failed',phase='first_failure_stop',failure=failure);write(OUT/'live.json',live)
        if active:
            sub=read(OUT/active/'live.json');sub.update(status='failed',phase='first_failure_stop',failure=failure);write(OUT/active/'live.json',sub)
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','execute']);globals()[p.parse_args().action]()
