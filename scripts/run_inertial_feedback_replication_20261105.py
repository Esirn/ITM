#!/usr/bin/env python3
"""Repeat both correction spaces across the fixed3weights x3noise plan."""
import argparse,fcntl,json,os,shutil,signal,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from itm.models.mdm_correction import ROOT,read,verify,artifact
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from baseline_test_common_20261102 import unique_artifacts,summarize,source_effects

PROTOCOL=ROOT/'docs/itm_rework/protocol/inertial_feedback_replication_20261105_v1'
RUN=ROOT/'outputs/itm_rework/method/inertial_feedback_replication_authorized_20261105_v1'
OUT=ROOT/'outputs/itm_rework/analysis/inertial-feedback-replication-20261105-v1'
INITIAL=ROOT/'outputs/itm_rework/analysis/inertial-feedback-probe-20261105-v1'
INITIAL_PROTOCOL=ROOT/'docs/itm_rework/protocol/inertial_feedback_probe_20261105_v1/plan.json'
SEEDS=(20261012,20261013,20261014);DRAWS=(20261112,20261113,20261114)
ARMS=('mdm_text','paired','conditional_text_cfg','posthoc_translation','feedback_translation','feedback_local')


def prepare():
    assert not any(p.exists() for p in (PROTOCOL,RUN,OUT))
    base=read(INITIAL_PROTOCOL)
    assert read(INITIAL/'completion_delivery.json')['status']=='completed'
    assert read(INITIAL/'independent-audit-final.json')['status']=='passed'
    jobs=[dict(id=f'{s}-{d}',training_seed=s,sampling_seed=d) for d in DRAWS for s in SEEDS if (s,d)!=(SEEDS[0],DRAWS[0])]
    ds=read(verify(base['dataset']));mm=read(ROOT/'docs/itm_rework/protocol/publication_multimodality_20261019_v1/plan.json')
    sources=[Path(__file__),INITIAL_PROTOCOL,INITIAL/'completion_delivery.json',INITIAL/'independent-audit-final.json',
        ROOT/'scripts/inertial_feedback_replication_worker_20261105.py',ROOT/'scripts/feedback_probe_analysis_20261105.py',
        ROOT/'scripts/run_inertial_feedback_probe_20261105.py',ROOT/'src/itm/models/inertial_sampling_feedback_20261105.py',
        ROOT/'src/itm/models/inertial_observation_control.py',ROOT/'scripts/check_inertial_feedback_replication_20261105.cjs',
        ROOT/'src/itm/demo/static/inertial-feedback-replication-20261105.html',ROOT/'src/itm/demo/static/inertial-feedback-replication-case-20261105.html',
        ROOT/'src/itm/demo/static/inertial-feedback-replication-case-20261105.js']
    deps=base['expected_artifacts']+[artifact(p) for p in sources]
    plans={}
    for job in jobs:
        s,d=job['training_seed'],job['sampling_seed'];refs={}
        model=next(m for m in mm['models'] if m['arm']=='controlnet' and m['training_seed']==s)
        paths=dict(mdm_text=ROOT/f'outputs/itm_rework/method/publication_head_full_authorized_20261014_v1/MDM-0-{d}/artifacts/pass.json',
            paired=ROOT/f'outputs/itm_rework/method/publication_controlnet_full_authorized_20261016_v1/controlnet-{s}-{d}/artifacts/pass.json',
            conditional_text_cfg=ROOT/f'outputs/itm_rework/analysis/overnight-control-20261104-v3/passes/conditional_text_cfg-{s}-{d}.json')
        for arm,path in paths.items():
            pp=read(path);rows=[]
            for ex in base['examples']:
                r=next(r for r in pp['rows'] if r['motion_id']==ex['motion_id'])
                row={k:r[k] for k in ['motion_id','source','metrics','training_seed','sampling_seed']}
                row.update(arm=arm,checkpoint=model['checkpoint'] if arm!='mdm_text' else None,reused=True,
                    random_plan_id=r.get('random_plan_id') or r['random_plans'][0]['random_plan_id'])
                if arm!='mdm_text':assert r['checkpoint']==model['checkpoint']
                rows.append(row)
            refs[arm]=dict(pass_artifact=artifact(path),rows=rows)
            deps += [artifact(path)]+[r['source'] for r in rows]
        deps.append(model['checkpoint'])
        plans[job['id']]=dict(base,version='inertial-feedback-replication-cell-v1',model=model,
            training_seed=s,sampling_seed=d,references=refs)
    deps=unique_artifacts(deps)
    for a in deps:verify(a)
    notes=[n for n in base['notes'] if not n.startswith(('One frozenControlNet','Three known baseline'))]
    notes[:0]=[
        'Predeclared3training seeds20261012/13/14 and3draws20261112/13/14. Same32sources and4excluded previews. Initialcell reused,8new cells; both feedback spaces retained irrespective of quality ranking.',
        'No new training,settings sweep,157val expansion or512test tuning. Per-operation strength/cap/damping/tolerance and seven clean-prediction steps identical to the initialcell.',
        '576new GPU corrections,288newCPUposthoc outputs and32historicalparity samples. Source intervals and between-training-seed spread reported separately.',
        'Main aggregate enters only complete3seed draw blocks; before the first block completes it displays the reused initialsingle-cell evidence. MDM deduplicated across training seeds.',
        'A lower acceleration error alone is not adoption. Evaluate local head/body jerk and bone variability as well as global quality,Matching and contact proxies.']
    budget=dict(absolute_seconds=14400,per_cell_seconds=2400,memory_bytes=8*1024**3,minimum_free_bytes=15*1024**3,
        maximum_output_bytes=4*1024**3,new_GPU_predictions=576,new_CPU_predictions=288,parity_samples=32,
        training_updates=0,first_failure_stop=True,automatic_failure_retry=False)
    PROTOCOL.mkdir(parents=True);OUT.mkdir(parents=True)
    plan=dict(version='inertial-feedback-replication-20261105-v1',jobs=jobs,expected_artifacts=deps,
        preferred_gpu_uuid=base['preferred_gpu_uuid'],protected_material=base['protected_material'],budget=budget,
        main_ids=base['main_ids'],preview_ids=base['preview_ids'],settings=base['settings'],notes=notes)
    write(PROTOCOL/'plan.json',plan)
    for job in jobs:
        job_id=job['id'];p=plans[job_id];p.update(expected_artifacts=deps,notes=notes);write(PROTOCOL/job_id/'plan.json',p)
        public=OUT/job_id;public.mkdir()
        for src in (INITIAL/'inputs').glob('*.json'):
            dst=public/'inputs'/src.name;dst.parent.mkdir(exist_ok=True);os.link(src,dst)
        write(public/'live.json',dict(status='prepared',phase='prepared',examples=p['examples'],main_ids=p['main_ids'],preview_ids=p['preview_ids'],
            arms=list(ARMS),completed_arms=[],summary=[],effects={},progress=None,notes=notes))
    write(OUT/'live.json',dict(status='prepared',phase='prepared',jobs=jobs,completed_jobs=[],active_job=None,
        summary=[],effects={},balanced_sampling_draws=[],notes=notes))
    aggregate();print(json.dumps(dict(status='prepared',newcells=8,newGPU=576,newCPU=288)),flush=True)


def aggregate():
    plan=read(PROTOCOL/'plan.json');live=read(OUT/'live.json')
    complete={(SEEDS[0],DRAWS[0]):INITIAL}
    for job in plan['jobs']:
        if job['id'] in live['completed_jobs']:complete[(job['training_seed'],job['sampling_seed'])]=OUT/job['id']
    balanced=[d for d in DRAWS if all((s,d) in complete for s in SEEDS)]
    selected={(s,d):p for (s,d),p in complete.items() if d in balanced} if balanced else {(SEEDS[0],DRAWS[0]):INITIAL}
    rows=[];seen_mdm=set()
    for (s,d),path in selected.items():
        for arm in ARMS:
            for r in read(path/'passes'/(arm+'.json'))['rows']:
                if r['motion_id'] not in plan['main_ids']:continue
                if arm=='mdm_text':
                    key=(d,r['motion_id'])
                    if key in seen_mdm:continue
                    seen_mdm.add(key)
                rows.append(r)
    summary=summarize(rows)
    keys=['head_acceleration_RMSE_m_s2','head_acceleration_P95_error_m_s2','matching_score','jerk_absolute_m_s3',
        'observed_relative_jerk_mean_m_s3','bone_length_temporal_std_mean_m','GT_contact_horizontal_speed_proxy_m_s']
    effects=source_effects(rows,[(a,'conditional_text_cfg') for a in ARMS if a.startswith(('feedback_','posthoc_'))],keys)
    live.update(summary=summary,effects=effects,balanced_sampling_draws=balanced,included_cells=[dict(training_seed=s,sampling_seed=d) for s,d in selected])
    write(OUT/'live.json',live);compact(OUT/'results.json',dict(status=live['status'],main_sources=32,extra_previews=4,
        included_cells=live['included_cells'],balanced_sampling_draws=balanced,summary=summary,effects=effects,notes=plan['notes'],no_population_FID=True))


def execute():
    from itm_contended_gpu_preflight import preflight_gpu
    assert not RUN.exists();RUN.mkdir(parents=True);plan=read(PROTOCOL/'plan.json');start=time.monotonic();deadline=start+plan['budget']['absolute_seconds']
    base_env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def protect():
        for a in plan['expected_artifacts']:verify(a)
        for p,h in plan['protected_material'].items():assert artifact(ROOT/p)['sha256']==h,p
        assert shutil.disk_usage(ROOT).free>=plan['budget']['minimum_free_bytes']
        assert sum(p.stat().st_size for d in (RUN,OUT) for p in d.rglob('*') if p.is_file())<=plan['budget']['maximum_output_bytes']
    def status(phase,job_id):
        live=read(OUT/'live.json');live.update(status='running',phase=phase,active_job=job_id);write(OUT/'live.json',live)
        write(RUN/'queue_status.json',dict(status='running',phase=phase,active_job=job_id,elapsed_seconds=time.monotonic()-start))
    def command(name,args,env,limit):
        with (RUN/(name+'.log')).open('x') as log:
            proc=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(RUN/(name+'-process.json'),dict(pid=proc.pid,command=args))
            try:
                if proc.wait(timeout=min(limit,max(1,deadline-time.monotonic()))):raise RuntimeError(name+' failed; '+str(RUN/(name+'.log')))
            except BaseException:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                proc.wait();raise
    try:
        protect()
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=RUN/'preflight')
            write(RUN/'execution.json',dict(plan=artifact(PROTOCOL/'plan.json'),started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),deadline_monotonic=deadline))
            for job in plan['jobs']:
                job_id=job['id'];(RUN/job_id).mkdir();env=dict(base_env,ITM_FEEDBACK_REPLICATION_JOB=job_id)
                write(RUN/job_id/'execution.json',dict(plan=artifact(PROTOCOL/job_id/'plan.json'),pid=os.getpid(),deadline_monotonic=min(deadline,time.monotonic()+plan['budget']['per_cell_seconds'])))
                worker=str(ROOT/'scripts/inertial_feedback_replication_worker_20261105.py')
                status('reference_and_posthoc',job_id);command(job_id+'-CPU',[sys.executable,worker,'initial_analysis'],env,600)
                checker=str(ROOT/'scripts/check_inertial_feedback_replication_20261105.cjs')
                command(job_id+'-posthoc-browser',['/home/a200/miniconda3/bin/node',checker,str(RUN/job_id/'checks/browser-posthoc'),'--job',job_id,'--arm','posthoc_translation'],env,600)
                status('GPU_feedback',job_id);command(job_id+'-GPU',[sys.executable,worker,'worker'],env,plan['budget']['per_cell_seconds'])
                sub=read(OUT/job_id/'live.json');assert len(sub['completed_arms'])==6;sub.update(status='completed',phase='completed');write(OUT/job_id/'live.json',sub)
                live=read(OUT/'live.json');live['completed_jobs'].append(job_id);write(OUT/'live.json',live);aggregate();protect()
            live=read(OUT/'live.json');live.update(status='completed',phase='completed',active_job=None);write(OUT/'live.json',live);aggregate()
            result=dict(status='completed',new_GPU_predictions=576,new_CPU_posthoc_predictions=288,reused_initial_cell=True,
                training_seeds=3,sampling_draws=3,main_sources=32,extra_previews=4,training_updates=0,elapsed_seconds=time.monotonic()-start)
            write(RUN/'queue_status.json',result);write(OUT/'completion_delivery.json',result)
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));write(RUN/'queue_status.json',dict(status='failed',failure=failure))
        live=read(OUT/'live.json');live.update(status='failed',phase='first_failure_stop',failure=failure);write(OUT/'live.json',live);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','execute']);a=parser.parse_args();globals()[a.action]()
