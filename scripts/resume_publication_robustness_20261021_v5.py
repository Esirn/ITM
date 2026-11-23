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
PROTOCOL = ROOT / 'docs/itm_rework/protocol/publication_robustness_recovery_20261021_v5'
ANALYSIS = ROOT / 'outputs/itm_rework/analysis/publication-robustness-recovery-20261021-v5'
RUN = ROOT / 'outputs/itm_rework/method/publication_robustness_recovery_authorized_20261021_v5'
DELIVERY = ROOT / 'outputs/itm_rework/protocol/publication_robustness_recovery_20261021_v5'
MIN_FREE = 8 * 1024**3
PREVIOUS_RUN = ROOT / "outputs/itm_rework/method/publication_robustness_recovery_authorized_20261021_v4"
PREVIOUS_ANALYSIS = ROOT / "outputs/itm_rework/analysis/publication-robustness-recovery-20261021-v4"
PREVIOUS_PROTOCOL = ROOT / "docs/itm_rework/protocol/publication_robustness_recovery_20261021_v4"


def bind():
    original.ANALYSIS, original.RUN = ANALYSIS, RUN


def storage(remaining_jobs=0):
    free = shutil.disk_usage(ROOT).free
    planpath = PROTOCOL / 'plan.json'
    bound = read(planpath)['budget']['per_job_output_bound_bytes'] if planpath.exists() else 0
    required = MIN_FREE + remaining_jobs*bound + 512*1024**2
    if free < required:
        raise OSError(f'Storage reserve and remaining output budget: {free} bytes free; require {required}')
    return free


def browser(destination, completed=False):
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = ['/home/a200/miniconda3/bin/node', str(ROOT / 'scripts/check_publication_robustness_recovery_frontend_v5.cjs'), str(destination)]
    if completed:
        command.append('--completed')
    with destination.with_suffix('.log').open('x') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1200)
    return artifact(destination / 'browser_check.json')


def results_browser(destination, completed=False):
    command=['/home/a200/miniconda3/bin/node',str(ROOT/'scripts/check_publication_robustness_results_v5.cjs'),str(destination)]
    if completed:command.append('--completed')
    with destination.with_suffix('.log').open('x') as log:
        subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)
    phase='full' if completed else 'first'
    result_dir=ROOT/('outputs/itm_rework/analysis/publication-robustness-results-20261021-v5-'+phase)
    receipt=artifact(destination/'browser_check.json')
    write(result_dir/'completion_delivery.json',dict(status='passed',numeric=artifact(result_dir/'results.json'),browser=receipt,model_calls=0))
    return receipt


def prepare():
    if any(p.exists() for p in [PROTOCOL, ANALYSIS, RUN, DELIVERY]):
        raise FileExistsError('A new recovery identity is required')
    old = read(PREVIOUS_PROTOCOL / 'plan.json')
    queue = read(PREVIOUS_RUN / 'queue_status.json')
    assert queue['status']=='failed' and queue['failure']['type']=='OSError' and 'Storage reserve' in queue['failure']['message']
    for a in old['expected_artifacts']:verify(a)
    completed=queue['inherited_completed_jobs']+queue['new_completed_jobs']
    assert len(completed)==len(set(completed))==46
    assert completed==[j['id'] for j in old['jobs'][:46]]
    inherited=[];new_rows=[];sizes=[]
    for job in old['jobs'][:46]:
        target=PREVIOUS_RUN/job['id'];path=target/'artifacts/pass.json';p=read(path)
        assert read(target/'worker_status.json')['status']=='completed' and len(p['rows'])==32
        assert artifact(path)['sha256']==artifact(PREVIOUS_ANALYSIS/'passes'/(job['id']+'.json'))['sha256']
        inherited.append(dict(job=job['id'],result=artifact(path),state=artifact(target/'worker_status.json')))
        if job['id'] in queue['new_completed_jobs']:
            new_rows.extend(p['rows'])
            case=PREVIOUS_ANALYSIS/'cases'/original.base_id(p['arm'],p['training_seed'],p['sampling_seed'])/p['variant']
            sizes.append(sum(f.stat().st_blocks*512 for directory in [target,case] for f in directory.rglob('*') if f.is_file()))
    # Replay only the new320 outputs; inherit the verified1152 audit by hash.
    original.ANALYSIS=PREVIOUS_ANALYSIS
    checks=original.audit_rows(old,new_rows)
    assert len(new_rows)==320 and checks['scalar_replays']==9920
    prior=read(verify(old['interruption_audit']));assert prior['verified_completed_outputs']==1152
    for item in prior['inherited']:verify(item['result']);verify(item['state'])
    # Disk cleanup may remove old files: recheck required artifact identities, without generation or metric reruns.
    source_assets={}
    for jid in completed:
        for row in read(PREVIOUS_RUN/jid/'artifacts/pass.json')['rows']:
            source_assets[row['source']['path']]=row['source']
    for reference in old['references'].values():
        verify(reference['result'])
        for row in reference['rows']:source_assets[row['source']['path']]=row['source']
    for value in source_assets.values():verify(value)
    for model in old['models']:verify(model['checkpoint'])
    pending=[j for j in old['jobs'] if j['id'] not in completed]
    assert len(pending)==8 and not any(j['clean_parity'] for j in pending)
    allocation_cap=max(2*max(sizes),old['budget']['per_job_output_bound_bytes'])
    free=shutil.disk_usage(ROOT).free
    required=MIN_FREE+allocation_cap*len(pending)+512*1024**2
    if free<required:raise OSError(f'Insufficient measured storage budget: {free} < {required}')
    PROTOCOL.mkdir(parents=True);DELIVERY.mkdir(parents=True)
    write(PROTOCOL/'interruption_audit.json',dict(status='passed',previous_plan=artifact(PREVIOUS_PROTOCOL/'plan.json'),
        previous_queue=artifact(PREVIOUS_RUN/'queue_status.json'),inherited_prior_audit=old['interruption_audit'],
        verified_completed_outputs=1472,newly_replayed_outputs=320,required_prediction_files_reverified=len(source_assets),**checks,cumulative_scalar_replays=45632,
        completed_jobs=46,remaining_jobs=8,remaining_outputs=256,inherited=inherited,free_bytes=free,
        observed_group_allocations_bytes=sizes,per_job_output_bound_bytes=allocation_cap,
        remaining_output_bound_bytes=allocation_cap*len(pending),additional_delivery_reserve_bytes=512*1024**2,
        minimum_disk_reserve_bytes=MIN_FREE,required_start_free_bytes=required,
        failure='Previousv4 stopped between complete jobs at the unchanged storage reserve. User has freed disk capacity; preserve all previous failures and use the same scientific configuration.',
        training_updates=0,model_generations=0))
    plan=copy.deepcopy(old)
    plan.update(version='publication-robustness-resource-recovery-20261021-v5',analysis_directory=str(ANALYSIS),
        previous_recovery_plan=artifact(PREVIOUS_PROTOCOL/'plan.json'),interruption_audit=artifact(PROTOCOL/'interruption_audit.json'),
        inherited_completed_jobs=completed,pending_jobs=pending)
    plan['budget'].update(recovery_new_samples=256,recovery_jobs=8,minimum_free_bytes=MIN_FREE,
        recovery_new_mdm_calls=256000,recovery_new_parity_replays=0,per_job_output_bound_bytes=allocation_cap,
        additional_delivery_reserve_bytes=512*1024**2,absolute_seconds=7200)
    plan['scientific_limits'] += [
        'Recovery v5 inherits46 complete jobs/1472 outputs after the prior1152 audit plus9920 scalar replays for320 outputs. Only8 pending jobs/256 outputs. User restored disk capacity. Scientific settings and source/noise identities unchanged.',
        'Storage admission uses8GiB base reserve plus a remaining-output bound: twice observed maximum allocated bytes per completed group, multiplied by remaining jobs, plus512MiB delivery reserve. Check before every group. No weights or historical artifacts deleted, no automatic retry.',
        'Two-hour queue bound,900-second job bound,8GiB CUDA allocation bound and original project lock. Previous fixed12GiB reserve failure remains evidence; no claim that the full robustness experiment had completed.']
    additions=[Path(__file__),PROTOCOL/'interruption_audit.json',PREVIOUS_PROTOCOL/'plan.json',PREVIOUS_RUN/'queue_status.json',
        ROOT/'src/itm/demo/static/robustness-recovery-v5-review.html',ROOT/'src/itm/demo/static/robustness-recovery-v5-review.js',
        ROOT/'scripts/check_publication_robustness_recovery_frontend_v5.cjs',ROOT/'scripts/analyze_publication_robustness_results_v5.py',ROOT/'scripts/check_publication_robustness_results_v5.cjs',ROOT/'outputs/itm_rework/protocol/publication_report_storage_dedup_20261021_v1/receipt.json']
    plan['expected_artifacts'] += [artifact(p) for p in additions]
    for a in plan['expected_artifacts']:verify(a)
    write(PROTOCOL/'plan.json',plan)
    ANALYSIS.mkdir()
    for name in ['GT','signals']:(ANALYSIS/name).symlink_to(PREVIOUS_ANALYSIS/name,target_is_directory=True)
    (ANALYSIS/'passes').mkdir()
    for path in sorted((PREVIOUS_ANALYSIS/'passes').glob('*.json')):
        p=read(path);assert p.get('reused') or p['id'] in completed
        (ANALYSIS/'passes'/path.name).symlink_to(path)
        arm,seed,sample,variant=(p[k] for k in ['arm','training_seed','sampling_seed','variant'])
        parent=ANALYSIS/'cases'/original.base_id(arm,seed,sample);parent.mkdir(parents=True,exist_ok=True)
        (parent/variant).symlink_to(PREVIOUS_ANALYSIS/'cases'/parent.name/variant,target_is_directory=True)
    live=read(PREVIOUS_ANALYSIS/'live.json');live.pop('failure',None)
    live.update(title='步骤21 · 单头IMU扰动（最后8组续接）',status='prepared',plan=artifact(PROTOCOL/'plan.json'),
        completed_samples=1472,progress=None,notes=plan['scientific_limits'])
    write(ANALYSIS/'live.json',live);bind();original.summarize(plan)
    print(dict(status='prepared',inherited=1472,new=256,free_bytes=free,required_free_bytes=required,plan=artifact(PROTOCOL/'plan.json')),flush=True)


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
        (RUN / jid).symlink_to(PREVIOUS_RUN / jid, target_is_directory=True)
    start = time.monotonic()
    deadline = start + plan['budget']['absolute_seconds']
    completed = []
    def publish(status, **extra):
        write(RUN / 'queue_status.json',dict(status=status,plan=artifact(planpath),
            inherited_completed_jobs=plan['inherited_completed_jobs'],new_completed_jobs=completed,
            completed_samples=1472+32*len(completed),new_samples=32*len(completed),
            remaining_samples=256-32*len(completed),elapsed_seconds=time.monotonic()-start,**extra))
    try:
        storage(len(plan['pending_jobs']))
        with (Path('/tmp') / ('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            live=read(ANALYSIS/'live.json');live.update(status='running',progress=None);write(ANALYSIS/'live.json',live)
            publish('running')
            for job in plan['pending_jobs']:
                free=storage(len(plan['pending_jobs'])-len(completed))
                target=RUN/job['id'];target.mkdir()
                context=dict(plan=artifact(planpath),job=job,gpu_uuid=plan['preferred_gpu_uuid'],sample_cap=32,
                    previous_samples=1472+32*len(completed),status_path=str(target/'worker_status.json'),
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
                case=ANALYSIS/'cases'/original.base_id(job['arm'],job['training_seed'],job['sampling_seed'])/job['variant']
                allocated=sum(f.stat().st_blocks*512 for directory in [target,case] for f in directory.rglob('*') if f.is_file())
                assert allocated<=plan['budget']['per_job_output_bound_bytes'], 'Output allocation cap exceeded'
                completed.append(job['id']);original.summarize(plan);publish('running')
                if len(completed)==1:
                    checks=original.audit_rows(plan,read(target/'artifacts/pass.json')['rows'])
                    subprocess.run([sys.executable,str(ROOT/'scripts/analyze_publication_robustness_results_v5.py'),'first'],cwd=ROOT,check=True,timeout=300)
                    receipt=browser(DELIVERY/'first-browser')
                    result_receipt=results_browser(DELIVERY/'first-results-browser')
                    write(ANALYSIS/'first_delivery.json',dict(status='passed',new_samples=32,inherited_samples=1472,**checks,browser=receipt,results_browser=result_receipt))
            original.final_audit(planpath)
            subprocess.run([sys.executable,str(ROOT/'scripts/analyze_publication_robustness_results_v5.py'),'full'],cwd=ROOT,check=True,timeout=300)
            receipt=browser(DELIVERY/'final-browser',True)
            result_receipt=results_browser(DELIVERY/'final-results-browser',True)
            write(ANALYSIS/'completion_delivery.json',dict(status='passed',numeric=artifact(ANALYSIS/'audit.json'),
                browser=receipt,results_browser=result_receipt,interruption_audit=plan['interruption_audit'],recovery_generated=256,inherited_complete=1472))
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
