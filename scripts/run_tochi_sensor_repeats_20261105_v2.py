#!/usr/bin/env python3
"""Complete matched sensor-configuration sampling; no user-study data or training."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np

from itm.models.mdm_correction import ROOT, read, verify, artifact
from run_expanded_canonical_training import write
from run_publication_test_main import compact
from baseline_test_common_20261102 import unique_artifacts, summarize, source_effects

PROTOCOL = ROOT/'docs/itm_rework/protocol/tochi_sensor_repeats_20261105_v2'
RUN = ROOT/'outputs/itm_rework/method/tochi_sensor_repeats_authorized_20261105_v2'
OUT = ROOT/'outputs/itm_rework/analysis/tochi-sensor-repeats-20261105-v2'
BASE = ROOT/'docs/itm_rework/protocol/transpose_sites_experiments_20261104_v2'
FIRST = ROOT/'outputs/itm_rework/analysis/transpose-sites-paper-edit-20261104-v3'
REPLICATION = ROOT/'outputs/itm_rework/analysis/forearm-replication-20261104-v2'
REPLICATION_RUN = ROOT/'outputs/itm_rework/method/forearm_replication_authorized_20261104_v2'
CONFIG = 'head_forearms'
SEEDS = (20261012, 20261013, 20261014)
DRAWS = (20261113, 20261114)


def bind(job_id):
    import run_transpose_sites_experiments_20261104_v2 as impl
    job = next(j for j in read(PROTOCOL/'plan.json')['jobs'] if j['id'] == job_id)
    impl.PROTOCOL, impl.RUN, impl.OUT = PROTOCOL/job_id, RUN/job_id, OUT/job_id
    impl.SEED, impl.DRAW = job['training_seed'], job['sampling_seed']
    return impl


def old_pass(group, job_id):
    path = ROOT/'outputs/itm_rework/method'/group/job_id/'artifacts/pass.json'
    p = read(path)
    assert len(p['rows']) == 157
    return dict(pass_artifact=artifact(path), embeddings=p['embeddings'], rows=[{k:r[k] for k in ('motion_id','source','metrics','training_seed','sampling_seed','checkpoint')} for r in p['rows']])


def prepare():
    assert not any(p.exists() for p in (PROTOCOL, RUN, OUT))
    completed = read(REPLICATION/'completion_delivery.json')
    assert completed['status'] == 'completed' and completed['paired_training_seeds'] == 3
    base = read(BASE/'plan.json')
    cn = read(ROOT/'docs/itm_rework/protocol/publication_controlnet_full_20261016_v1/plan.json')
    hf = read(ROOT/'docs/itm_rework/protocol/publication_head_full_20261014_v1/plan.json')
    checkpoints = {}
    for seed in SEEDS:
        if seed == SEEDS[0]:
            p = read(FIRST/'passes/head_forearms.json')
            checkpoints[str(seed)] = p['rows'][0]['checkpoint']
        else:
            checkpoints[str(seed)] = artifact(REPLICATION_RUN/str(seed)/'formal/head_forearms/artifacts/controlnet/checkpoint-8000.pt')
    jobs = [dict(id=f'{seed}-{draw}', training_seed=seed, sampling_seed=draw)
            for draw in DRAWS for seed in SEEDS]
    dependencies = base['expected_artifacts'] + [artifact(p) for p in (
        Path(__file__), BASE/'plan.json', REPLICATION/'completion_delivery.json',
        ROOT/'scripts/run_transpose_sites_experiments_20261104_v2.py',
        ROOT/'scripts/check_tochi_sensor_repeats_20261105_v2.cjs',
        ROOT/'src/itm/demo/static/tochi-sensor-repeats-20261105-v2.html',
        ROOT/'src/itm/demo/static/tochi-sensor-case-20261105-v2.html',
        ROOT/'src/itm/demo/static/tochi-sensor-case-20261105-v2.js')]
    dependencies += list(checkpoints.values())
    plans = {}
    for job in jobs:
        seed, draw = job['training_seed'], job['sampling_seed']
        cjob = next(j for j in cn['jobs'] if j['training_seed'] == seed and j['sampling_seed'] == draw)
        mjob = next(j for j in hf['jobs'] if j['arm'] == 'MDM' and j['sampling_seed'] == draw)
        refs = dict(head=old_pass('publication_controlnet_full_authorized_20261016_v1', cjob['id']),
                    MDM=old_pass('publication_head_full_authorized_20261014_v1', mjob['id']))
        for ref in refs.values():
            dependencies += [ref['pass_artifact'], ref['embeddings']] + [r['source'] for r in ref['rows']]
        plans[job['id']] = dict(base, version='tochi-sensor-repeat-job-v1', training_seed=seed,
                               sampling_seed=draw, references=refs)
    dependencies = unique_artifacts(dependencies)
    assert not any('/paper/' in a['path'] for a in dependencies)
    for a in dependencies:
        verify(a)
    plan = dict(version='tochi-sensor-repeats-20261105-v2', predecessor_failure=artifact(ROOT/'outputs/itm_rework/method/tochi_sensor_repeats_authorized_20261105_v1/queue_status.json'), jobs=jobs, checkpoints=checkpoints,
        preferred_gpu_uuid=base['preferred_gpu_uuid'], dataset=base['dataset'],
        expected_artifacts=dependencies,
        protected_material={p:h for p,h in base['protected_hashes'].items() if not p.startswith('paper/')},
        budget=dict(absolute_seconds=21600, per_job_seconds=2700, new_predictions=942,
                    parity_samples=4, training_updates=0, maximum_memory_bytes=8*1024**3,
                    minimum_free_bytes=15*1024**3, maximum_output_bytes=5*1024**3,
                    first_failure_stop=True, automatic_failure_retry=False),
        notes=[
            'TOCHI target authorized by user2026-11-05. Technical evidence for sensor coverage, not evidence of usability, comfort, agency or creative efficiency.',
            'Same1280train/157val, fixed original3training weights, absoluteIMU encoding,1000DDPM steps and addressed source noise. No retraining,512test tuning or best-of selection.',
            'Complete missing2sampling draws for head+bilateralforearm; reuse first draw and paired head-only/MDM outputs. NativeMDM has3draws of one model, not3trained seeds.',
            'Report each157population FID before averaging draws within training seed and then training seeds; do not pool repeated conditions into a largerFID sample.',
            'Live aggregate includes balanced3seed blocks only after a complete new draw. Per-job pages expose intermediate completed groups with explicit sampling identities.',
            'Every new group: independent decoder/scalar/semantic replay plus real-browser all157x6site checks. First failure stops; immutable predecessors preserved.',
            'Given-input-orientation acceleration only; no independently generated sensor orientation/fullIMU score. Calibration, normalizations and sensor-placement mapping unchanged.',
            'Sensor-count experiments cannot establish wearable burden or user preference; those require a real-device study. No new participant recruitment, messages, recordings or paper edits.'])
    PROTOCOL.mkdir(parents=True)
    OUT.mkdir(parents=True)
    write(PROTOCOL/'plan.json', plan)
    inputs = FIRST/'inputs'
    for job in jobs:
        job_id = job['id']
        p = plans[job_id]
        p['expected_artifacts'] = dependencies
        p['scope'] = plan['notes']
        write(PROTOCOL/job_id/'plan.json', p)
        public = OUT/job_id
        public.mkdir()
        for src in inputs.glob('*.json'):
            dst = public/'inputs'/src.name
            dst.parent.mkdir(exist_ok=True)
            os.link(src, dst)
        for name in ('data_audit.json','data_status.json'):
            os.link(FIRST/name, public/name)
        write(public/'live.json', dict(status='prepared', phase='prepared', examples=p['examples'],
            configs=p['configs'], completed_probes=[], completed_formal=[CONFIG], completed_full=[],
            progress=None, summary=[], notes=plan['notes']))
    write(OUT/'live.json', dict(status='prepared', phase='prepared', jobs=jobs, completed_jobs=[],
        active_job=None, summary=[], balanced_sampling_draws=[20261112], notes=plan['notes']))
    aggregate()
    print(json.dumps(dict(status='prepared', jobs=len(jobs), new_predictions=942)), flush=True)


def aggregate():
    plan = read(PROTOCOL/'plan.json')
    live = read(OUT/'live.json')
    draws = [20261112] + [d for d in DRAWS if all(j['id'] in live['completed_jobs'] for j in plan['jobs'] if j['sampling_seed'] == d)]
    passes = []
    for seed in SEEDS:
        initial = FIRST if seed == SEEDS[0] else REPLICATION/str(seed)
        for arm in ('head', CONFIG):
            p = read(initial/'passes'/(arm+'.json'))
            # Initial reused head rows lack the seed field in their pass header.
            passes.append(dict(p, training_seed=seed, sampling_seed=20261112))
        for draw in draws[1:]:
            for arm in ('head', CONFIG):
                p = read(OUT/f'{seed}-{draw}'/'passes'/(arm+'.json'))
                passes.append(dict(p, training_seed=seed, sampling_seed=draw))
    passes.append(dict(read(FIRST/'passes/MDM.json'), training_seed=None, sampling_seed=20261112))
    for draw in draws[1:]:
        passes.append(dict(read(OUT/f'{SEEDS[0]}-{draw}'/'passes/MDM.json'), training_seed=None, sampling_seed=draw))
    rows = [r for p in passes for r in p['rows']]
    summary = summarize(rows)
    for g in summary:
        pp = [p for p in passes if p['arm'] == g['arm']]
        seed_values = [float(np.mean([p['FID_fullbody'] for p in pp if p['training_seed'] == seed]))
                       for seed in dict.fromkeys(p['training_seed'] for p in pp)]
        g.update(FID_fullbody=float(np.mean(seed_values)),
                 FID_seed_std=float(np.std(seed_values,ddof=1)) if len(seed_values)>1 else None,
                 sampling_draws_per_model=len(draws), independent_models=len(seed_values))
    live.update(summary=summary, balanced_sampling_draws=draws)
    write(OUT/'live.json', live)
    compact(OUT/'results.json', dict(status=live['status'], summary=summary,
        paired_training_seeds=list(SEEDS), balanced_sampling_draws=draws,
        complete_population_FIDs=[dict(arm=p['arm'], training_seed=p['training_seed'],
            sampling_seed=p['sampling_seed'], FID_fullbody=p['FID_fullbody']) for p in passes],
        effects=source_effects(rows, [(CONFIG,'head')], [
            'head_acceleration_RMSE_m_s2','left_forearm_acceleration_RMSE_m_s2',
            'right_forearm_acceleration_RMSE_m_s2','matching_score','jerk_absolute_m_s3']), notes=plan['notes']))


def execute():
    import torch
    from itm_contended_gpu_preflight import preflight_gpu
    assert not RUN.exists()
    RUN.mkdir(parents=True)
    plan = read(PROTOCOL/'plan.json')
    started = time.monotonic()
    deadline = started + plan['budget']['absolute_seconds']
    torch.set_num_threads(2)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=plan['preferred_gpu_uuid'],
        PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'), OMP_NUM_THREADS='2',
        MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    checker = str(ROOT/'scripts/check_tochi_sensor_repeats_20261105_v2.cjs')
    node = '/home/a200/miniconda3/bin/node'
    def protect():
        for p,h in plan['protected_material'].items():
            assert artifact(ROOT/p)['sha256'] == h, p
    def status(phase, job_id):
        live=read(OUT/'live.json');live.update(status='running', phase=phase, active_job=job_id)
        write(OUT/'live.json',live)
        write(RUN/'queue_status.json',dict(status='running',phase=phase,active_job=job_id,
                                         elapsed_seconds=time.monotonic()-started))
    def command(name, args, limit):
        assert shutil.disk_usage(ROOT).free >= plan['budget']['minimum_free_bytes'], 'Disk reserve'
        size = sum(p.stat().st_size for d in (RUN,OUT) for p in d.rglob('*') if p.is_file())
        assert size < plan['budget']['maximum_output_bytes'], 'Output cap'
        with (RUN/(name+'.log')).open('x') as log:
            child=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            write(RUN/(name+'-process.json'),dict(pid=child.pid,command=args))
            stop=min(deadline,time.monotonic()+limit)
            try:
                while child.poll() is None:
                    if time.monotonic()>stop: raise TimeoutError(name+' deadline')
                    time.sleep(1)
                if child.returncode: raise RuntimeError(name+' failed: '+str(RUN/(name+'.log')))
            except BaseException:
                if child.poll() is None:
                    os.killpg(child.pid,signal.SIGKILL);child.wait()
                raise
    try:
        for a in plan['expected_artifacts']: verify(a)
        protect()
        with (Path('/tmp')/('itm-b0-'+plan['preferred_gpu_uuid']+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            preflight_gpu(plan['preferred_gpu_uuid'],evidence_dir=RUN/'preflight')
            write(RUN/'execution.json',dict(plan=artifact(PROTOCOL/'plan.json'), deadline_monotonic=deadline,
                started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid()))
            for index,job in enumerate(plan['jobs']):
                job_id=job['id'];impl=bind(job_id);p=read(PROTOCOL/job_id/'plan.json')
                ds,data,mean,std=impl.load_data(p);cal=read(verify(p['calibration']))
                (RUN/job_id).mkdir()
                write(RUN/job_id/'execution.json',dict(plan=artifact(PROTOCOL/job_id/'plan.json'), deadline_monotonic=deadline))
                target=RUN/job_id/'formal'/CONFIG/'artifacts/controlnet/checkpoint-8000.pt'
                target.parent.mkdir(parents=True);os.link(verify(plan['checkpoints'][str(job['training_seed'])]),target)
                status('reference_metrics',job_id);impl.references(p,ds,data,mean,std,cal)
                command(job_id+'-browser-input',[node,checker,str(RUN/job_id/'checks/browser-input'),
                    '--job',job_id,'--mode','input','--config',CONFIG],600)
                # One replay at each new draw checks addressed noise; two cases per replay.
                if job['training_seed'] == SEEDS[0]:
                    status('historical_parity',job_id)
                    command(job_id+'-parity',[sys.executable,str(Path(__file__).resolve()),'parity','--job',job_id],600)
                status('sampling',job_id)
                command(job_id+'-sample',[sys.executable,str(Path(__file__).resolve()),'sample','--job',job_id],plan['budget']['per_job_seconds'])
                status('numeric_validation',job_id)
                command(job_id+'-numeric',[sys.executable,str(Path(__file__).resolve()),'verify','--job',job_id],600)
                command(job_id+'-browser-full',[node,checker,str(RUN/job_id/'checks/browser-full'),
                    '--job',job_id,'--mode','full','--config',CONFIG],600)
                sub=read(OUT/job_id/'live.json');sub.update(status='completed',phase='completed',completed_full=[CONFIG],progress=None)
                write(OUT/job_id/'live.json',sub);impl.publish_summary(p)
                live=read(OUT/'live.json');live['completed_jobs'].append(job_id);write(OUT/'live.json',live)
                aggregate();protect()
            live=read(OUT/'live.json');live.update(status='completed',phase='completed',active_job=None)
            write(OUT/'live.json',live);aggregate();protect()
            result=dict(status='completed',new_predictions=942,paired_training_seeds=3,
                        sampling_draws_per_model=3,training_updates=0,elapsed_seconds=time.monotonic()-started)
            write(OUT/'completion_delivery.json',result);write(RUN/'queue_status.json',result)
    except BaseException as e:
        failure=dict(type=type(e).__name__,message=str(e))
        live=read(OUT/'live.json');live.update(status='failed',phase='first_failure_stop',failure=failure)
        write(OUT/'live.json',live);write(RUN/'queue_status.json',dict(status='failed',failure=failure))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','execute','sample','verify','parity'])
    parser.add_argument('--job')
    args=parser.parse_args()
    if args.action in ('prepare','execute'):
        globals()[args.action]()
    else:
        impl=bind(args.job)
        if args.action=='sample': impl.sample(CONFIG)
        elif args.action=='verify': impl.verify_full(CONFIG)
        else: impl.sample('head',parity=True)
