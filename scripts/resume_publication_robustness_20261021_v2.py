#!/usr/bin/env python3
"""New resource-recovery identity; preserve the failed queue and reuse verified passes."""
import argparse
import copy
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import run_publication_robustness as original
from itm.models.mdm_correction import ROOT, artifact, read, verify
from run_expanded_canonical_training import write

OLD_PROTOCOL = original.PROTOCOL
OLD_ANALYSIS = original.ANALYSIS
OLD_RUN = original.RUN
PROTOCOL = ROOT / 'docs/itm_rework/protocol/publication_robustness_recovery_20261021_v2'
ANALYSIS = ROOT / 'outputs/itm_rework/analysis/publication-robustness-recovery-20261021-v2'
RUN = ROOT / 'outputs/itm_rework/method/publication_robustness_recovery_authorized_20261021_v2'
DELIVERY = ROOT / 'outputs/itm_rework/protocol/publication_robustness_recovery_20261021_v2'
MIN_FREE = 12 * 1024**3


def bind():
    original.ANALYSIS, original.RUN = ANALYSIS, RUN


def storage():
    free = shutil.disk_usage(ROOT).free
    if free < MIN_FREE:
        raise OSError(f'Storage reserve: {free} bytes free; require {MIN_FREE}')
    return free


def browser(destination, completed=False):
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = ['/home/a200/miniconda3/bin/node', str(ROOT / 'scripts/check_publication_robustness_recovery_frontend_v2.cjs'), str(destination)]
    if completed:
        command.append('--completed')
    with destination.with_suffix('.log').open('x') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
    return artifact(destination / 'browser_check.json')


def prepare():
    if any(p.exists() for p in [PROTOCOL, ANALYSIS, RUN, DELIVERY]):
        raise FileExistsError('A new recovery identity is required')
    free = storage()
    old = read(OLD_PROTOCOL / 'plan.json')
    queue = read(OLD_RUN / 'queue_status.json')
    assert queue['status'] == 'failed'
    for a in old['expected_artifacts']:
        verify(a)
    completed = queue['completed_jobs']
    assert len(completed) == len(set(completed)) == 17
    assert completed == [j['id'] for j in old['jobs'][:17]]
    inherited = []
    rows = []
    for job in old['jobs'][:17]:
        path = OLD_RUN / job['id'] / 'artifacts/pass.json'
        p = read(path)
        assert read(OLD_RUN / job['id'] / 'worker_status.json')['status'] == 'completed'
        assert len(p['rows']) == 32
        assert artifact(path)['sha256'] == artifact(OLD_ANALYSIS / 'passes' / (job['id'] + '.json'))['sha256']
        inherited.append(dict(job=job['id'],result=artifact(path),state=artifact(OLD_RUN / job['id'] / 'worker_status.json')))
        rows.extend(p['rows'])
    # Verification reads saved arrays; no generation, encoder calls, or retries.
    audit_identity = artifact(ROOT/'docs/itm_rework/protocol/publication_robustness_recovery_20261021_v1/interruption_audit.json')
    prior_audit = read(verify(audit_identity))
    assert prior_audit['old_plan'] == artifact(OLD_PROTOCOL/'plan.json')
    for item in prior_audit['inherited']:
        verify(item['result']);verify(item['state'])
    checks = {k:prior_audit[k] for k in ['scalar_replays','source_noise_groups','corruption_fingerprint_groups']}
    assert len(rows) == 544 and checks['scalar_replays'] == 16864
    pending = [j for j in old['jobs'] if j['id'] not in completed]
    assert len(pending) == 37 and not any(j['clean_parity'] for j in pending)
    PROTOCOL.mkdir(parents=True)
    DELIVERY.mkdir(parents=True)
    write(PROTOCOL / 'interruption_audit.json', dict(status='passed',old_plan=artifact(OLD_PROTOCOL / 'plan.json'),
        old_queue=artifact(OLD_RUN / 'queue_status.json'),completed_jobs=17,verified_completed_outputs=544,
        remaining_jobs=37,remaining_outputs=1184,**checks,inherited=inherited,free_bytes=free,
        failure='Original ENOSPC interrupted job18; preserve its log, partial NPZ and truncated JSON. Only complete passes reused.',
        orphan_failed_attempt_included_in_completed_count=False,training_updates=0,model_generations=0))
    plan = copy.deepcopy(old)
    plan.update(version='publication-robustness-resource-recovery-20261021-v2',analysis_directory=str(ANALYSIS),
        original_plan=artifact(OLD_PROTOCOL / 'plan.json'),interruption_audit=artifact(PROTOCOL / 'interruption_audit.json'),
        inherited_completed_jobs=completed,pending_jobs=pending)
    plan['budget'].update(recovery_new_samples=1184,recovery_jobs=37,minimum_free_bytes=MIN_FREE,
        recovery_new_mdm_calls=1184000,recovery_new_parity_replays=0)
    plan['scientific_limits'] += [
        'Resource recovery v2 uses a monitored exec session after the v1 background launcher disappeared without a complete first pass. V1 partial files are preserved and not reused. Resource recovery only: 17 complete passes/544 outputs inherited after SHA, 16864 metric replays and public-motion parity. 37 jobs/1184 outputs generated in a new directory. Scientific settings and source/noise identities unchanged.',
        'The old failed queue and its incomplete eighteenth attempt remain evidence; its partial output is not reused. Completed experiment counts exclude this interrupted attempt; total actual compute is not certified by completed counters.',
        'Per-job storage preflight requires 12GiB free, in addition to GPU lock, six-hour queue deadline, 900-second job deadline, 8GiB allocation bound and first-failure stop. No automatic retry.']
    additions = [Path(__file__),ROOT / 'src/itm/demo/static/robustness-recovery-v2-review.html',
        ROOT / 'src/itm/demo/static/robustness-recovery-v2-review.js',ROOT / 'scripts/check_publication_robustness_recovery_frontend_v2.cjs',
        PROTOCOL / 'interruption_audit.json',ROOT/'docs/itm_rework/protocol/publication_robustness_recovery_20261021_v1/interruption_audit.json',ROOT/'outputs/itm_rework/method/publication_robustness_recovery_authorized_20261021_v1/queue_status.json',OLD_PROTOCOL / 'plan.json',OLD_RUN / 'queue_status.json']
    plan['expected_artifacts'] += [artifact(p) for p in additions]
    for a in plan['expected_artifacts']:
        verify(a)
    write(PROTOCOL / 'plan.json', plan)
    ANALYSIS.mkdir()
    # Links target only complete immutable artifacts. New partial/output paths are independent.
    for name in ['GT', 'signals']:
        (ANALYSIS / name).symlink_to(OLD_ANALYSIS / name, target_is_directory=True)
    (ANALYSIS / 'passes').mkdir()
    for path in sorted((OLD_ANALYSIS / 'passes').glob('*.json')):
        p = read(path)
        assert p.get('reused') or p['id'] in completed
        (ANALYSIS / 'passes' / path.name).symlink_to(path)
        arm, seed, sample, variant = (p[k] for k in ['arm', 'training_seed', 'sampling_seed', 'variant'])
        parent = ANALYSIS / 'cases' / original.base_id(arm, seed, sample)
        parent.mkdir(parents=True, exist_ok=True)
        (parent / variant).symlink_to(OLD_ANALYSIS / 'cases' / parent.name / variant, target_is_directory=True)
    live = read(OLD_ANALYSIS / 'live.json')
    for key in ['failure','execution_interrupted','remaining_samples']:
        live.pop(key, None)
    live.update(title='步骤21 · 单头IMU扰动（磁盘恢复续接）',status='prepared',plan=artifact(PROTOCOL / 'plan.json'),
        completed_samples=544,progress=None,notes=plan['scientific_limits'])
    write(ANALYSIS / 'live.json', live)
    bind()
    original.summarize(plan)
    print(dict(status='prepared',inherited=544,new=1184,plan=artifact(PROTOCOL / 'plan.json')),flush=True)


def execute():
    if RUN.exists():
        raise FileExistsError(RUN)
    bind()
    planpath = PROTOCOL / 'plan.json'
    plan = read(planpath)
    assert read(ROOT / 'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    for a in plan['expected_artifacts']:
        verify(a)
    RUN.mkdir()
    for jid in plan['inherited_completed_jobs']:
        (RUN / jid).symlink_to(OLD_RUN / jid, target_is_directory=True)
    start = time.monotonic()
    deadline = start + plan['budget']['absolute_seconds']
    completed = []
    def publish(status, **extra):
        write(RUN / 'queue_status.json',dict(status=status,plan=artifact(planpath),
            inherited_completed_jobs=plan['inherited_completed_jobs'],new_completed_jobs=completed,
            completed_samples=544+32*len(completed),new_samples=32*len(completed),
            remaining_samples=1184-32*len(completed),elapsed_seconds=time.monotonic()-start,**extra))
    try:
        storage()
        with (Path('/tmp') / ('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            live=read(ANALYSIS/'live.json');live.update(status='running',progress=None);write(ANALYSIS/'live.json',live)
            publish('running')
            for job in plan['pending_jobs']:
                free=storage()
                target=RUN/job['id'];target.mkdir()
                context=dict(plan=artifact(planpath),job=job,gpu_uuid=plan['preferred_gpu_uuid'],sample_cap=32,
                    previous_samples=544+32*len(completed),status_path=str(target/'worker_status.json'),
                    deadline_monotonic=min(deadline,time.monotonic()+900),free_bytes_before=free)
                write(target/'execution.json',context)
                def check():
                    if time.monotonic()>=context['deadline_monotonic']:raise TimeoutError('Recovery queue deadline')
                original.preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=target/'preflight',check=check)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),
                    OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
                command=[sys.executable,str(Path(__file__).resolve()),'worker','--context',str(target/'execution.json'),'--output',str(target/'artifacts')]
                with (target/'worker.log').open('x') as log:
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    write(target/'process.json',dict(pid=child.pid,command=command))
                    try:code=child.wait(timeout=max(.01,context['deadline_monotonic']-time.monotonic()))
                    except BaseException:child.kill();child.wait();raise
                assert code==0 and read(target/'worker_status.json')['status']=='completed',f'Worker failed: {job["id"]}'
                completed.append(job['id']);original.summarize(plan);publish('running')
                if len(completed)==1:
                    checks=original.audit_rows(plan,read(target/'artifacts/pass.json')['rows'])
                    receipt=browser(DELIVERY/'first-browser')
                    write(ANALYSIS/'first_delivery.json',dict(status='passed',new_samples=32,inherited_samples=544,**checks,browser=receipt))
            original.final_audit(planpath)
            receipt=browser(DELIVERY/'final-browser',True)
            write(ANALYSIS/'completion_delivery.json',dict(status='passed',numeric=artifact(ANALYSIS/'audit.json'),
                browser=receipt,interruption_audit=plan['interruption_audit'],recovery_generated=1184,inherited_complete=544))
            live=read(ANALYSIS/'live.json');live.update(status='completed',progress=None);write(ANALYSIS/'live.json',live)
            publish('completed')
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e));publish('failed',failure=failure)
        live=read(ANALYSIS/'live.json');live.update(status='failed',progress=None,failure=failure);write(ANALYSIS/'live.json',live)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','execute','worker'])
    parser.add_argument('--context',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='execute':execute()
    else:
        bind();original.worker(PROTOCOL/'plan.json',args.context.resolve(),args.output.resolve())
