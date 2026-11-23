#!/usr/bin/env python3
"""Recover a vanished launcher; preserve history and reuse the frozen worker.

Only the23 uncompleted stage3 jobs run after user-restored storage.
No completed sample replay, stage4, or automatic failure retry.
"""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

import run_publication_test_main as original
from itm.models.mdm_correction import ROOT, artifact, read, verify
from run_expanded_canonical_training import write

PROTOCOL = ROOT/'docs/itm_rework/protocol/publication_test_stage3_recovery_20261022_v2'
RUN = ROOT/'outputs/itm_rework/method/publication_test_stage3_recovery_authorized_20261022_v2'
DELIVERY = ROOT/'outputs/itm_rework/protocol/publication_test_stage3_recovery_20261022_v2'
OLD = original.RUN/'stage3'
SCIENTIFIC = original.PROTOCOL/'plan.json'
SEED = 20261113


def partition(jobs, completed):
    names = [j['id'] for j in jobs]
    if len(completed)!=len(set(completed)) or completed!=names[:len(completed)]:
        raise ValueError('Completed jobs must be the exact frozen unique prefix')
    return jobs[len(completed):]


def parity(before, after):
    with np.load(before) as a, np.load(after) as b:
        for key in ['normalized_humanml263', 'motion', 'frame_mask']:
            np.testing.assert_array_equal(a[key], b[key])


def prepare():
    if any(p.exists() for p in [PROTOCOL,RUN,DELIVERY]):raise FileExistsError('Fresh recovery identity required')
    p=read(SCIENTIFIC)
    assert artifact(SCIENTIFIC)['sha256']=='742ccbd5cff6ae6821af64bddcd6c287f2f10b6913685d184ff876f8d1a603ff'
    stop=ROOT/'outputs/itm_rework/protocol/publication_test_stage3_storage_stop_20261022_v1/audit.json'
    audited=read(stop);assert audited['status']=='passed' and audited['cumulative_stage3_scalar_replays']==88288
    q=read(verify(audited['recovery_queue']));assert q['status']=='failed' and q['failure']['type']=='OSError'
    assert artifact(OLD/'queue_status.json')['sha256']==audited['canonical_queue']['sha256']
    pending=partition([j for j in p['jobs'] if j['stage']==3],q['completed_jobs'])
    assert len(q['completed_jobs'])==89 and len(pending)==23 and pending[0]['id']=='controlnet-20261013-20261113--group12'
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    for a in p['expected_artifacts']:verify(a)
    for a in [audited['previous_stage3_audit'],audited['recovery_plan'],audited['generator']]:verify(a)
    for s in [1,2]:
        d=read(original.ANALYSIS/f'stage{s}_delivery.json')
        for k in ['numeric','browser']:assert read(verify(d[k]))['status']=='passed'
    reporting_dependencies=[]
    for name in ['publication-test-main-stage1-results-20261021-v1','publication-test-main-stage2-results-20261022-v1']:
        report=ROOT/'outputs/itm_rework/analysis'/name
        d=read(report/'completion_delivery.json');assert d['status']=='passed'
        checked=read(verify(d['numeric']));assert checked['status']=='passed'
        verify(checked['results']);verify(d['browser'])
        reporting_dependencies += [artifact(report/'completion_delivery.json'),d['numeric'],checked['results'],d['browser']]
    for example in p['examples']:verify(example['input'])
    expected={j['id'] for j in p['jobs'] if j['stage']<3 or j['stage']==3 and j['id'] in q['completed_jobs']}
    entries=original.slim_passes();assert len(entries)==201 and {e['id'] for e in entries}==expected
    verified=0
    for e in entries:
        verify(e['archive']);verify(e['embeddings']);assert len(e['rows'])==32
        for r in e['rows']:
            verify(r['source']);public=read(original.ANALYSIS/'cases'/e['population']/(r['motion_id']+'.json'))
            assert public['metrics']==r['metrics'] and public['provenance']['input']==r['input']
            verified+=1
    assert verified==6432
    for job in pending:assert not (original.ANALYSIS/'rows'/(job['id']+'.json')).exists()
    free=shutil.disk_usage(ROOT).free
    required=p['budget']['minimum_free_bytes']+23*p['budget']['per_job_output_bound_bytes']+p['budget']['delivery_reserve_bytes']
    assert free>=required
    PROTOCOL.mkdir(parents=True);DELIVERY.mkdir(parents=True)
    shutil.copyfile(OLD/'queue_status.json',DELIVERY/'original_queue_status.json')
    write(DELIVERY/'resumption_audit.json',dict(status='passed',stop_audit=artifact(stop),old_queue_snapshot=artifact(DELIVERY/'original_queue_status.json'),
        inherited_stage3_outputs=2848,inherited_stage3_scalar_replays=88288,required_prediction_files_reverified=verified,required_inputs_reverified=512,
        required_pass_files_reverified=201,remaining_jobs=23,remaining_outputs=736,free_bytes=free,required_free_bytes=required,
        model_calls=0,training_updates=0,formal_test_admitted=False))
    deps=[artifact(Path(__file__)),artifact(DELIVERY/'resumption_audit.json'),artifact(DELIVERY/'original_queue_status.json'),
        artifact(ROOT/'scripts/check_publication_test_stage3_recovery_v2_first.cjs'),artifact(ROOT/'scripts/analyze_publication_test_stage3_full_20261022.py'),
        artifact(ROOT/'scripts/check_publication_test_stage3_full_20261022.cjs'),artifact(ROOT/'scripts/publication_head_fid_verification.py'),
        artifact(ROOT/'scripts/analyze_publication_test_storage_balanced_20261022.py'),artifact(ROOT/'tests/test_publication_test_stage3_storage_v2.py')]+reporting_dependencies
    write(PROTOCOL/'plan.json',dict(version='publication-test-stage3-resource-recovery-20261022-v2',scientific_plan=artifact(SCIENTIFIC),
        interruption_audit=artifact(DELIVERY/'resumption_audit.json'),inherited_completed_jobs=q['completed_jobs'],pending_jobs=pending,
        first_job_sources=[p['examples'][i]['motion_id'] for i in pending[0]['indices']],partial_outputs=[],preferred_gpu_uuid=p['preferred_gpu_uuid'],expected_artifacts=deps,
        budget=dict(seconds=3*3600,jobs=23,samples=736,parity_replays=0,per_job_seconds=900,
            per_job_output_bound_bytes=p['budget']['per_job_output_bound_bytes'],minimum_free_bytes=p['budget']['minimum_free_bytes'],
            delivery_reserve_bytes=p['budget']['delivery_reserve_bytes'],memory_bytes=p['budget']['memory_bytes'],automatic_failure_retry=False,first_failure_stop=True),
        scientific_configuration_changed=False,formal_test_admitted=False))
    print(dict(status='prepared',inherited=2848,pending=736,prediction_files_verified=6432,free_bytes=free,required_bytes=required,plan=artifact(PROTOCOL/'plan.json')),flush=True)


def execute():
    if RUN.exists():raise FileExistsError('No automatic recovery retry')
    recovery=read(PROTOCOL/'plan.json');plan=read(verify(recovery['scientific_plan']))
    for a in recovery['expected_artifacts']+plan['expected_artifacts']:verify(a)
    RUN.mkdir();start=time.monotonic();deadline=start+recovery['budget']['seconds'];completed=[]
    stage_jobs=[j for j in plan['jobs'] if j['stage']==3]
    def publish(status,**extra):
        all_done=recovery['inherited_completed_jobs']+completed
        live_status=dict(status=status,stage=3,completed_jobs=all_done,stage_samples=32*len(all_done),
            completed_samples=3584+32*len(all_done),total_samples=10752,elapsed_seconds=time.monotonic()-start,
            elapsed_scope='Recovery wall time only; original interruption snapshot preserved separately.',
            recovery_plan=artifact(PROTOCOL/'plan.json'),inherited_samples=2848,recovery_samples=32*len(completed),**extra)
        write(RUN/'queue_status.json',live_status)
        write(OLD/'queue_status.json',live_status)
    try:
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            live=read(original.ANALYSIS/'live.json');live.update(status='running',stage=3,progress=None,
                recovery_plan=artifact(PROTOCOL/'plan.json'));write(original.ANALYSIS/'live.json',live);publish('running')
            for job in recovery['pending_jobs']:
                free=shutil.disk_usage(ROOT).free
                required=plan['budget']['minimum_free_bytes']+(23-len(completed))*plan['budget']['per_job_output_bound_bytes']+plan['budget']['delivery_reserve_bytes']
                if free<required:raise OSError(f'Storage budget {free} < {required}')
                target=RUN/job['id'];target.mkdir()
                context=dict(plan=recovery['scientific_plan'],recovery_plan=artifact(PROTOCOL/'plan.json'),job=job,
                    gpu_uuid=plan['preferred_gpu_uuid'],previous_samples=6432+32*len(completed),status_path=str(target/'worker_status.json'),
                    deadline_monotonic=min(deadline,time.monotonic()+900))
                write(target/'execution.json',context)
                def check():
                    if time.monotonic()>=context['deadline_monotonic']:raise TimeoutError('Recovery deadline')
                original.preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=target/'preflight',check=check)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),
                    OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
                command=[sys.executable,str(ROOT/'scripts/run_publication_test_main.py'),'worker','--context',str(target/'execution.json'),'--output',str(target/'artifacts')]
                with (target/'worker.log').open('x') as log:
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    write(target/'process.json',dict(pid=child.pid,command=command))
                    try:code=child.wait(timeout=max(.01,context['deadline_monotonic']-time.monotonic()))
                    except BaseException:child.kill();child.wait();raise
                assert code==0 and read(target/'worker_status.json')['status']=='completed',f'Worker failed:{job["id"]}'
                case=original.ANALYSIS/'cases'/job['population'];mids=[plan['examples'][i]['motion_id'] for i in job['indices']]
                size=sum(f.stat().st_blocks*512 for f in target.rglob('*') if f.is_file())+sum((case/(mid+'.json')).stat().st_blocks*512 for mid in mids)
                assert size<=plan['budget']['per_job_output_bound_bytes']
                if not completed:
                    for row in recovery['partial_outputs']:
                        parity(verify(row['prediction']),target/'artifacts'/(row['motion_id']+'.npz'))
                completed.append(job['id']);original.summarize(plan);publish('running')
                if len(completed)==1:
                    numeric=original.audit(plan,[job]);write(DELIVERY/'first_numeric.json',dict(**numeric,exact_partial_replays=0))
                    dest=DELIVERY/'first-browser'
                    command=['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_test_stage3_recovery_v2_first.cjs'),str(dest),'--stage','3']
                    with (DELIVERY/'first-browser.log').open('x') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
                    write(DELIVERY/'first_delivery.json',dict(status='passed',numeric=artifact(DELIVERY/'first_numeric.json'),
                        browser=artifact(dest/'browser_check.json'),formal_test_admitted=False))
            checked=original.audit(plan,stage_jobs);write(original.ANALYSIS/'stage3_audit.json',checked)
            receipt=original.browser(original.DELIVERY/'stage3-browser',3)
            write(original.ANALYSIS/'stage3_delivery.json',dict(status='passed',numeric=artifact(original.ANALYSIS/'stage3_audit.json'),
                browser=receipt,recovery_plan=artifact(PROTOCOL/'plan.json'),formal_test_admitted=False))
            report=ROOT/'outputs/itm_rework/analysis/publication-test-main-stage3-results-20261022-v1'
            with (DELIVERY/'full-results.log').open('x') as log:
                subprocess.run([sys.executable,str(ROOT/'scripts/analyze_publication_test_stage3_full_20261022.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
            dest=DELIVERY/'full-results-browser'
            with (DELIVERY/'full-results-browser.log').open('x') as log:
                subprocess.run(['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_test_stage3_full_20261022.cjs'),str(dest)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
            write(report/'completion_delivery.json',dict(status='passed',numeric=artifact(report/'audit.json'),browser=artifact(dest/'browser_check.json'),formal_test_admitted=False))
            write(DELIVERY/'completion_delivery.json',dict(status='passed',stage3=artifact(original.ANALYSIS/'stage3_delivery.json'),
                results_report=artifact(report/'completion_delivery.json'),first=artifact(DELIVERY/'first_delivery.json'),interruption_audit=recovery['interruption_audit'],inherited=2848,
                recovered=736,exact_partial_replays=0,formal_test_admitted=False))
            live=read(original.ANALYSIS/'live.json');live.update(status='stage_completed',stage=3,progress=None);write(original.ANALYSIS/'live.json',live);publish('completed')
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));publish('failed',failure=failure)
        live=read(original.ANALYSIS/'live.json');live.update(status='failed',progress=None,failure=failure);write(original.ANALYSIS/'live.json',live);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','execute'])
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    else:execute()
