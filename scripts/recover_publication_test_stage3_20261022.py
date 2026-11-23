#!/usr/bin/env python3
"""Recover a vanished launcher; preserve history and reuse the frozen worker.

Only the49 uncompleted stage3 jobs run. No stage4 or automatic failure retry.
The15 interrupted outputs are replayed as a fixed parity check, never selected.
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

PROTOCOL = ROOT/'docs/itm_rework/protocol/publication_test_stage3_recovery_20261022_v1'
RUN = ROOT/'outputs/itm_rework/method/publication_test_stage3_recovery_authorized_20261022_v1'
DELIVERY = ROOT/'outputs/itm_rework/protocol/publication_test_stage3_recovery_20261022_v1'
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
    if any(p.exists() for p in [PROTOCOL,RUN,DELIVERY]):
        raise FileExistsError('Fresh recovery identity required')
    p = read(SCIENTIFIC)
    assert artifact(SCIENTIFIC)['sha256']=='742ccbd5cff6ae6821af64bddcd6c287f2f10b6913685d184ff876f8d1a603ff'
    q = read(OLD/'queue_status.json')
    jobs = [j for j in p['jobs'] if j['stage']==3]
    pending = partition(jobs,q['completed_jobs'])
    assert q['status']=='running' and q['stage_samples']==2016 and len(pending)==49
    for pid in [1945167,2050520]:
        assert not Path(f'/proc/{pid}').exists(), 'Original process still exists'
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    for a in p['expected_artifacts']:verify(a)
    for s in [1,2]:
        d=read(original.ANALYSIS/f'stage{s}_delivery.json')
        for k in ['numeric','browser']:assert read(verify(d[k]))['status']=='passed'
    # The original stage3 has no final audit. Audit every completed output now.
    checked=original.audit(p,jobs[:63])
    assert checked['samples']==2016 and checked['scalar_replays']==62496
    for job in jobs[:63]:
        state=read(OLD/job['id']/'worker_status.json')
        assert state['status']=='completed'
        index=read(original.ANALYSIS/'rows'/(job['id']+'.json'))
        assert len(index['rows'])==32
        for row in index['rows']:verify(row['source'])
    interrupted=OLD/pending[0]['id']
    state=read(interrupted/'worker_status.json')
    partial=sorted((interrupted/'artifacts').glob('*.npz'))
    assert state['status']=='running' and state['samples']==15 and len(partial)==15
    assert not (interrupted/'artifacts/pass.json.gz').exists()
    assert not (original.ANALYSIS/'rows'/(pending[0]['id']+'.json')).exists()
    free=shutil.disk_usage(ROOT).free
    required=p['budget']['minimum_free_bytes']+49*p['budget']['per_job_output_bound_bytes']+p['budget']['delivery_reserve_bytes']
    assert free>=required
    PROTOCOL.mkdir(parents=True);DELIVERY.mkdir(parents=True)
    for name in ['queue_status.json']:
        shutil.copyfile(OLD/name,DELIVERY/('original_'+name))
    saved=[]
    for name in ['worker_status.json','execution.json','process.json','worker.log']:
        src=interrupted/name;dst=DELIVERY/('original_partial_'+name)
        shutil.copyfile(src,dst);saved.append(artifact(dst))
    partial_rows=[]
    for src in partial:
        public=original.ANALYSIS/'cases'/pending[0]['population']/(src.stem+'.json')
        dst=DELIVERY/'original_partial_public'/public.name;dst.parent.mkdir(exist_ok=True)
        os.link(public,dst)
        partial_rows.append(dict(motion_id=src.stem,prediction=artifact(src),public_snapshot=artifact(dst)))
    write(DELIVERY/'interruption_audit.json',dict(**checked,original_queue_snapshot=artifact(DELIVERY/'original_queue_status.json'),
        original_processes_absent=[1945167,2050520],failure_cause='Processes exited; no terminating exception recorded. Cause unknown.',
        partial_outputs=partial_rows,partial_metadata=saved,remaining_jobs=49,remaining_outputs=1568,
        free_bytes=free,required_free_bytes=required,model_calls=0,training_updates=0))
    dependencies=[artifact(Path(__file__)),artifact(ROOT/'scripts/check_publication_test_stage3_recovery_first.cjs'),
        artifact(ROOT/'tests/test_publication_test_stage3_recovery.py'),artifact(DELIVERY/'interruption_audit.json'),
        artifact(DELIVERY/'original_queue_status.json')]+saved
    write(PROTOCOL/'plan.json',dict(version='publication-test-stage3-recovery-20261022-v1',scientific_plan=artifact(SCIENTIFIC),
        interruption_audit=artifact(DELIVERY/'interruption_audit.json'),inherited_completed_jobs=q['completed_jobs'],
        pending_jobs=pending,first_job_sources=[p['examples'][i]['motion_id'] for i in pending[0]['indices']],
        partial_outputs=partial_rows,preferred_gpu_uuid=p['preferred_gpu_uuid'],expected_artifacts=dependencies,
        budget=dict(seconds=5*3600,jobs=49,samples=1568,parity_replays=15,per_job_seconds=900,
            per_job_output_bound_bytes=p['budget']['per_job_output_bound_bytes'],minimum_free_bytes=p['budget']['minimum_free_bytes'],
            delivery_reserve_bytes=p['budget']['delivery_reserve_bytes'],memory_bytes=p['budget']['memory_bytes'],
            automatic_failure_retry=False,first_failure_stop=True),
        preservation='Original queue snapshot, logs, metadata and partial public files retained; completed predictions unchanged. Canonical queue is a live lifecycle status, updated with recovery provenance.',
        scientific_configuration_changed=False,formal_test_admitted=False))
    print(dict(status='prepared',inherited=2016,pending=1568,parity_replays=15,scalar_replays=62496,plan=artifact(PROTOCOL/'plan.json')),flush=True)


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
            recovery_plan=artifact(PROTOCOL/'plan.json'),inherited_samples=2016,recovery_samples=32*len(completed),**extra)
        write(RUN/'queue_status.json',live_status)
        write(OLD/'queue_status.json',live_status)
    try:
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            live=read(original.ANALYSIS/'live.json');live.update(status='running',stage=3,progress=None,
                recovery_plan=artifact(PROTOCOL/'plan.json'));write(original.ANALYSIS/'live.json',live);publish('running')
            for job in recovery['pending_jobs']:
                free=shutil.disk_usage(ROOT).free
                required=plan['budget']['minimum_free_bytes']+(49-len(completed))*plan['budget']['per_job_output_bound_bytes']+plan['budget']['delivery_reserve_bytes']
                if free<required:raise OSError(f'Storage budget {free} < {required}')
                target=RUN/job['id'];target.mkdir()
                context=dict(plan=recovery['scientific_plan'],recovery_plan=artifact(PROTOCOL/'plan.json'),job=job,
                    gpu_uuid=plan['preferred_gpu_uuid'],previous_samples=5600+32*len(completed),status_path=str(target/'worker_status.json'),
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
                    numeric=original.audit(plan,[job]);write(DELIVERY/'first_numeric.json',dict(**numeric,exact_partial_replays=15))
                    dest=DELIVERY/'first-browser'
                    command=['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_test_stage3_recovery_first.cjs'),str(dest),'--stage','3']
                    with (DELIVERY/'first-browser.log').open('x') as log:subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
                    write(DELIVERY/'first_delivery.json',dict(status='passed',numeric=artifact(DELIVERY/'first_numeric.json'),
                        browser=artifact(dest/'browser_check.json'),formal_test_admitted=False))
            checked=original.audit(plan,stage_jobs);write(original.ANALYSIS/'stage3_audit.json',checked)
            receipt=original.browser(original.DELIVERY/'stage3-browser',3)
            write(original.ANALYSIS/'stage3_delivery.json',dict(status='passed',numeric=artifact(original.ANALYSIS/'stage3_audit.json'),
                browser=receipt,recovery_plan=artifact(PROTOCOL/'plan.json'),formal_test_admitted=False))
            write(DELIVERY/'completion_delivery.json',dict(status='passed',stage3=artifact(original.ANALYSIS/'stage3_delivery.json'),
                first=artifact(DELIVERY/'first_delivery.json'),interruption_audit=recovery['interruption_audit'],inherited=2016,
                recovered=1568,exact_partial_replays=15,formal_test_admitted=False))
            live=read(original.ANALYSIS/'live.json');live.update(status='stage_completed',stage=3,progress=None);write(original.ANALYSIS/'live.json',live);publish('completed')
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));publish('failed',failure=failure)
        live=read(original.ANALYSIS/'live.json');live.update(status='failed',progress=None,failure=failure);write(original.ANALYSIS/'live.json',live);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','execute'])
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    else:execute()
