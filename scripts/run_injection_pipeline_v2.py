#!/usr/bin/env python3
"""Bounded probe -> fresh training -> full-population injection ablation delivery."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from itm.models.mdm_correction import ROOT, read, verify, artifact
from run_expanded_canonical_training import write


def execute(probe_plan, output):
    if output.exists(): raise FileExistsError(output)
    probe = read(probe_plan)
    assert probe['stage'] == 'probe'
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    for item in probe['expected_artifacts']: verify(item)
    output.mkdir(parents=True); start = time.monotonic(); deadline = start + 50400
    status = dict(status='running', phase='prepared', probe_plan=artifact(probe_plan),
                  absolute_budget_seconds=50400, first_failure_stop=True, automatic_failure_retry=False, stages=[])
    env = dict(os.environ, PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    python = sys.executable

    def publish():
        status['elapsed_seconds'] = time.monotonic()-start; write(output/'status.json', status)

    def stage(name, command, limit):
        before = time.monotonic(); remaining = min(limit, deadline-before)
        if remaining <= 0: raise TimeoutError('Injection ablation pipeline deadline')
        status['phase'] = name; publish(); print(name, 'started', flush=True)
        with (output/(name+'.log')).open('x') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            status['active_process'] = dict(pid=child.pid, command=command); publish()
            try:
                code = child.wait(timeout=remaining)
                if code: raise RuntimeError(name+' exited '+str(code))
            except BaseException:
                if child.poll() is None:
                    try: os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError: pass
                    try: child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        try: os.killpg(child.pid, signal.SIGKILL)
                        except ProcessLookupError: pass
                        child.wait()
                raise
        status['stages'].append(dict(phase=name, status='completed', elapsed_seconds=time.monotonic()-before,
                                    log=artifact(output/(name+'.log'))))
        status.pop('active_process', None); publish()

    runner = str(ROOT/'scripts/run_publication_injection_v2.py')
    observer = str(ROOT/'scripts/analyze_publication_injection_v2.py')
    publish()
    try:
        runtime_delivery=ROOT/'outputs/itm_rework/protocol/publication_injection_ric_runtime_20261019_v2'
        stage('ric_historical_replay',[python,str(ROOT/'scripts/verify_mdm_ric_only.py'),'--plan',str(probe_plan),'--output',str(runtime_delivery)],330)
        assert read(runtime_delivery/'receipt.json')['status']=='passed'
        status['ric_runtime_replay']=artifact(runtime_delivery/'receipt.json');publish()
        for mode in ('probe', 'formal'):
            protocol = ROOT/f'docs/itm_rework/protocol/publication_injection_{mode}_20261019_v2'
            path = probe_plan if mode == 'probe' else protocol/'plan.json'
            run = ROOT/f'outputs/itm_rework/method/publication_injection_{mode}_authorized_20261019_v2'
            delivery = ROOT/f'outputs/itm_rework/protocol/publication_injection_{mode}_delivery_20261019_v2'
            if mode == 'formal':
                stage('prepare_formal', [python, runner, 'prepare', '--stage', mode, '--output', str(protocol)], 1200)
                status['training_plan'] = artifact(path); publish()
            current = read(path)
            stage(mode, [python, runner, 'execute', '--plan', str(path), '--run', str(run)], current['queue_budget']['absolute_seconds']+300)
            stage(mode+'_delivery', [python, observer, 'observe', '--plan', str(path), '--run', str(run), '--output', str(delivery)], 1200)
            receipt = Path(current['analysis_directory'])/'completion_observer.json'
            assert read(receipt)['status'] == 'completed'
            status[mode+'_delivery'] = artifact(receipt); publish()
        full_protocol = ROOT/'docs/itm_rework/protocol/publication_injection_full_20261019_v2'
        full_run = ROOT/'outputs/itm_rework/method/publication_injection_full_authorized_20261019_v2'
        full_delivery = ROOT/'outputs/itm_rework/protocol/publication_injection_full_delivery_20261019_v2'
        sampler = str(ROOT/'scripts/run_publication_injection_full_v2.py')
        stage('freeze_full_protocol', [python, sampler, 'prepare', '--output', str(full_protocol)], 1200)
        full_path = full_protocol/'plan.json'; full = read(full_path)
        status['full_plan'] = artifact(full_path); publish()
        assert len(full['jobs']) == 9 and full['budget']['samples'] == 1413
        stage('full_sampling', [python, sampler, 'execute', '--plan', str(full_path), '--run', str(full_run)], full['budget']['absolute_seconds']+300)
        stage('full_delivery', [python, str(ROOT/'scripts/observe_publication_injection_full_v2.py'), '--plan', str(full_path),
                                '--run', str(full_run), '--output', str(full_delivery)], 1200)
        receipt = Path(full['analysis_directory'])/'completion_delivery.json'
        assert read(receipt)['status'] == 'passed'
        status.update(status='completed', phase='completed', full_delivery=artifact(receipt), active_method_changed=False)
        publish()
    except BaseException as error:
        status.update(status='failed', failure=dict(type=type(error).__name__, message=str(error))); publish(); raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--plan', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); execute(args.plan.resolve(), args.output.resolve())
