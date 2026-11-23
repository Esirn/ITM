#!/usr/bin/env python3
"""Finish only the unsampled final placement after a known paper-hash stop.

The old GPU worker remains untouched. Numerical, memory, time and source
failures never qualify. This new identity permits only the two paper hashes
explicitly captured from the user's abstract/introduction revision request.
"""
import argparse,fcntl,json,os,signal,subprocess,sys,time,shutil
from pathlib import Path
from datetime import datetime,timezone
from itm.models.mdm_correction import ROOT,read,verify,artifact
from run_expanded_canonical_training import write

OLD_PROTOCOL=ROOT/'docs/itm_rework/protocol/transpose_sites_experiments_20261104_v2'
OLD_RUN=ROOT/'outputs/itm_rework/method/transpose_sites_experiments_authorized_20261104_v2'
OLD_OUT=ROOT/'outputs/itm_rework/analysis/transpose-sites-20261104-v2'
PROTOCOL=ROOT/'docs/itm_rework/protocol/transpose_sites_paper_edit_20261104_v3'
RUN=ROOT/'outputs/itm_rework/method/transpose_sites_paper_edit_authorized_20261104_v3'
OUT=ROOT/'outputs/itm_rework/analysis/transpose-sites-paper-edit-20261104-v3'
PAPER=('paper/latex-ITM/sec-cn/0_abstract.tex','paper/latex-ITM/sec-cn/1_introduction.tex')


def eligible(status,changed,allowed):
    failure=status.get('failure',{})
    return (status.get('status')=='failed' and failure.get('type')=='AssertionError'
        and failure.get('message') in allowed and bool(changed)
        and set(changed)<=set(allowed) and all(changed[p]==allowed[p] for p in changed))


def prepare():
    assert not PROTOCOL.exists() and not RUN.exists() and not OUT.exists()
    old=read(OLD_PROTOCOL/'plan.json');edit=read(ROOT/'outputs/itm_rework/paper/intro_insights_20261104_v1/static_check.json')
    assert edit['abstract_unchanged'] and edit['accepted_introduction_prefix_unchanged'] and not edit['new_undefined_citations']
    hashes={p:artifact(ROOT/p)['sha256'] for p in PAPER}
    assert all(hashes[a['path']]==a['sha256'] for a in edit['after'])
    changed={p:artifact(ROOT/p)['sha256'] for p,h in old['protected_hashes'].items() if artifact(ROOT/p)['sha256']!=h}
    assert set(changed)==set(PAPER) and all(changed[p]==hashes[p] for p in changed)
    PROTOCOL.mkdir(parents=True)
    deps=old['expected_artifacts']+[artifact(p) for p in [Path(__file__),ROOT/'tests/test_authorized_paper_edit_transition_20261104.py',OLD_PROTOCOL/'plan.json',OLD_RUN/'execution.json',
        ROOT/'outputs/itm_rework/paper/intro_insights_20261104_v1/edit_scope.json',ROOT/'outputs/itm_rework/paper/intro_insights_20261104_v1/static_check.json',
        ROOT/'src/itm/demo/static/transpose-sites-paper-edit-20261104-v3.html',ROOT/'src/itm/demo/static/transpose-sites-paper-edit-20261104-v3.js',ROOT/'scripts/check_transpose_sites_paper_edit_20261104_v3.cjs']]
    plan=dict(old,version='transpose-sites-authorized-paper-edit-v3',expected_artifacts=deps,
        protected_hashes=dict(old['protected_hashes'],**hashes),
        authorized_paper_edit=dict(paths=list(PAPER),sha256=hashes,request='User explicitly asked to complete Introduction Challenge/idea/contribution and supplied the agreed revised Abstract/Introduction. Abstract and accepted Introduction prefix unchanged by this edit.',
            changes_since_training_plan=changed,edit_scope=artifact(ROOT/'outputs/itm_rework/paper/intro_insights_20261104_v1/edit_scope.json')),
        current_frontend_alias=artifact(ROOT/'src/itm/demo/static/transpose-sites-current-20261104.html'),
        previous_plan=artifact(OLD_PROTOCOL/'plan.json'),previous_execution=artifact(OLD_RUN/'execution.json'),
        continuation_budget=dict(training_updates=0,maximum_new_predictions=157,maximum_gpu_workers=1,maximum_worker_seconds=2700,absolute_deadline_inherited=True),
        transition_rule='Only paper AssertionError on the two exact authorized digests, five complete8000 trainings and four passed157 full groups; final six-sensor full sampling must not have started. Other failures stop without retry.')
    write(PROTOCOL/'plan.json',plan)
    print(json.dumps(dict(status='prepared',wait_only=True,training_updates=0,maximum_new_predictions=157,authorized_paper_paths=list(PAPER))),flush=True)


def worker(action):
    import run_transpose_sites_experiments_20261104_v2 as implementation
    implementation.PROTOCOL,implementation.RUN,implementation.OUT=PROTOCOL,RUN,OUT
    if action=='sample':implementation.sample('six')
    elif action=='verify':implementation.verify_full('six')


def execute():
    assert not RUN.exists();RUN.mkdir(parents=True)
    plan=read(PROTOCOL/'plan.json');previous=read(verify(plan['previous_execution']));deadline=previous['deadline_monotonic'];start=time.monotonic()
    write(RUN/'execution.json',dict(plan=artifact(PROTOCOL/'plan.json'),deadline_monotonic=deadline,pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()))
    def status(phase,**extra):write(RUN/'queue_status.json',dict(status='running',phase=phase,elapsed_seconds=time.monotonic()-start,**extra))
    try:
        for a in plan['expected_artifacts']:verify(a)
        status('waiting_for_original_queue',original=str(OLD_RUN))
        while time.monotonic()<deadline:
            q=read(OLD_RUN/'queue_status.json')
            if q['status']=='completed':
                write(RUN/'completion_delivery.json',dict(status='not_needed',original_completed=True,new_predictions=0,training_updates=0));write(RUN/'queue_status.json',dict(status='completed',phase='not_needed'));return
            if q['status']=='failed':break
            time.sleep(5)
        else:raise TimeoutError('Original absolute experiment deadline reached while waiting')
        old=read(verify(plan['previous_plan']));changed={p:artifact(ROOT/p)['sha256'] for p,h in old['protected_hashes'].items() if artifact(ROOT/p)['sha256']!=h}
        if not eligible(q,changed,plan['authorized_paper_edit']['sha256']):raise RuntimeError('Original stop is outside the authorized paper-edit transition: '+json.dumps(q))
        live=read(OLD_OUT/'live.json');expected=set(plan['new_configs'])
        assert set(live['completed_formal'])==expected
        assert set(live['completed_full'])==expected-{'six'}
        assert not (OLD_RUN/'predictions/six').exists() and not (OLD_OUT/'passes/six.json').exists()
        for config in expected:
            state=read(OLD_RUN/'formal'/config/'worker_status.json');assert state['status']=='completed' and state['updates']=={'controlnet':8000}
        for config in expected-{'six'}:
            assert read(OLD_RUN/'checks'/('full-'+config+'.json'))['status']=='passed'
            assert read(OLD_RUN/'checks'/('browser-full-'+config)/'browser_check.json')['status']=='passed'
        point=read(OLD_RUN/'formal/six/artifacts/point-8000.json');checkpoint=point['checkpoints']['controlnet'];verify(checkpoint)
        from itm_contended_gpu_preflight import preflight_gpu
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if deadline-time.monotonic()<1800:raise TimeoutError('Insufficient original time for final157 evaluation and checks')
            assert shutil.disk_usage(ROOT).free>=plan['budget']['minimum_free_bytes']
            preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=RUN/'preflight')
            for a in plan['expected_artifacts']:verify(a)
            for p,h in plan['protected_hashes'].items():assert artifact(ROOT/p)['sha256']==h,p
            OUT.mkdir(parents=True);copied=[]
            for name in ['inputs','passes','cases','training']:
                for source in sorted((OLD_OUT/name).rglob('*')):
                    if not source.is_file():continue
                    target=OUT/source.relative_to(OLD_OUT);target.parent.mkdir(parents=True,exist_ok=True);os.link(source,target);copied.append(artifact(source))
            for name in ['data_audit.json','data_status.json']:
                source=OLD_OUT/name;os.link(source,OUT/name);copied.append(artifact(source))
            weight=RUN/'formal/six/artifacts/controlnet/checkpoint-8000.pt';weight.parent.mkdir(parents=True);os.link(verify(checkpoint),weight)
            write(RUN/'handoff.json',dict(status='passed',original_stop=q,authorized_changed_files=changed,checkpoint=checkpoint,source_files=copied,
                passed_full_configs=sorted(expected-{'six'}),all_five_8000_trainings_complete=True,old_final_sampling_started=False))
            live.update(status='running',phase='authorized_paper_edit_recovery',plan=artifact(PROTOCOL/'plan.json'),failure=None,progress=None,recovery=dict(reason='Two exact user-authorized paper changes; all scientific inputs/weights unchanged.',old_stop=q));write(OUT/'live.json',live)
            # This current alias is outside the frozen experimental source list.
            alias=ROOT/'src/itm/demo/static/transpose-sites-current-20261104.html';before=alias.read_text();write(RUN/'frontend_alias_before.json',dict(artifact=artifact(alias),content=before))
            if artifact(alias)==plan['current_frontend_alias']:
                alias.write_text(before.replace('transpose-sites-20261104-v2.js','transpose-sites-paper-edit-20261104-v3.js').replace('analysis-assets/transpose-sites-20261104-v2','analysis-assets/transpose-sites-paper-edit-20261104-v3'))
            env=dict(os.environ,PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            def command(name,args,limit):
                status(name)
                with (RUN/(name+'.log')).open('x') as log:
                    child=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);write(RUN/(name+'-process.json'),dict(pid=child.pid,command=args))
                    try:code=child.wait(timeout=min(limit,max(1,deadline-time.monotonic())))
                    except BaseException:os.killpg(child.pid,signal.SIGKILL);child.wait();raise
                if code:raise RuntimeError(name+' failed; see '+str(RUN/(name+'.log')))
            path=str(Path(__file__).resolve())
            command('final-six-sampling',[sys.executable,path,'sample'],2700)
            command('final-six-numeric',[sys.executable,path,'verify'],600)
            command('final-six-browser',['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_transpose_sites_paper_edit_20261104_v3.cjs'),str(RUN/'checks/browser-full-six'),'--mode','full','--config','six'],600)
            from run_transpose_sites_experiments_20261104_v2 import publish_summary
            import run_transpose_sites_experiments_20261104_v2 as implementation
            implementation.OUT=OUT
            live=read(OUT/'live.json');live['completed_full'].append('six');live.update(status='completed',phase='completed',progress=None);write(OUT/'live.json',live);publish_summary(plan)
            for p,h in plan['protected_hashes'].items():assert artifact(ROOT/p)['sha256']==h,p
            write(OUT/'completion_delivery.json',dict(status='completed',formal_configs=5,new_full_predictions_this_identity=157,reused_full_configs=4,training_updates_this_identity=0,training_seeds=1,sampling_draws=1,
                protected_files=len(plan['protected_hashes']),authorized_paper_changes=list(PAPER),stopped_utc=datetime.now(timezone.utc).isoformat()))
            write(RUN/'queue_status.json',dict(status='completed',phase='completed',elapsed_seconds=time.monotonic()-start))
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));write(RUN/'queue_status.json',dict(status='failed',phase='first_failure_stop',failure=failure))
        if (OUT/'live.json').exists():live=read(OUT/'live.json');live.update(status='failed',phase='first_failure_stop',failure=failure);write(OUT/'live.json',live)
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','execute','sample','verify']);a=p.parse_args()
    if a.action in ['sample','verify']:worker(a.action)
    else:globals()[a.action]()
