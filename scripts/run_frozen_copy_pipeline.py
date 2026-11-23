#!/usr/bin/env python3
"""Bounded train -> delivery -> frozen final-weight sampling -> delivery pipeline."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from itm.models.mdm_correction import ROOT,read,verify,artifact
from run_expanded_canonical_training import write


def execute(plan_path,output):
    if output.exists():raise FileExistsError(output)
    plan=read(plan_path)
    assert plan['stage']=='formal' and read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    for a in plan['expected_artifacts']:verify(a)
    output.mkdir(parents=True);start=time.monotonic();deadline=start+46800
    status=dict(status='running',phase='prepared',training_plan=artifact(plan_path),
        absolute_budget_seconds=46800,automatic_failure_retry=False,first_failure_stop=True,stages=[])
    def publish():
        status['elapsed_seconds']=time.monotonic()-start;write(output/'status.json',status)
    def stage(name,command,limit):
        status.update(phase=name);publish();print(name,'started',flush=True)
        before=time.monotonic();remaining=min(limit,deadline-before)
        if remaining<=0:raise TimeoutError('Pipeline absolute deadline')
        with (output/(name+'.log')).open('x') as log:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            status['active_process']=dict(pid=child.pid,command=command);publish()
            try:
                code=child.wait(timeout=remaining)
                if code:raise RuntimeError(name+' exited '+str(code))
            except BaseException:
                # Only this stage's own process group, including its GPU worker.
                if child.poll() is None:
                    try:os.killpg(child.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        try:os.killpg(child.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                        child.wait()
                raise
        status['stages'].append(dict(phase=name,status='completed',elapsed_seconds=time.monotonic()-before,log=artifact(output/(name+'.log'))))
        status.pop('active_process',None);publish();print(name,'completed',flush=True)
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    python=sys.executable
    training_run=ROOT/'outputs/itm_rework/method/publication_frozen_copy_formal_authorized_20261016_v1'
    training_delivery=ROOT/'outputs/itm_rework/protocol/publication_frozen_copy_formal_delivery_20261016_v2'
    full_protocol=ROOT/'docs/itm_rework/protocol/publication_frozen_copy_full_20261016_v1'
    full_run=ROOT/'outputs/itm_rework/method/publication_frozen_copy_full_authorized_20261016_v1'
    full_delivery=ROOT/'outputs/itm_rework/protocol/publication_frozen_copy_full_delivery_20261016_v1'
    publish()
    try:
        stage('training',[python,str(ROOT/'scripts/run_publication_frozen_copy_v2.py'),'execute','--plan',str(plan_path),'--run',str(training_run)],plan['queue_budget']['absolute_seconds']+300)
        stage('training_delivery',[python,str(ROOT/'scripts/analyze_publication_frozen_copy_v2.py'),'observe','--plan',str(plan_path),'--run',str(training_run),'--output',str(training_delivery)],900)
        assert read(Path(plan['analysis_directory'])/'completion_observer.json')['status']=='completed'
        stage('freeze_full_protocol',[python,str(ROOT/'scripts/run_publication_frozen_copy_full.py'),'prepare','--output',str(full_protocol)],1200)
        full_plan=full_protocol/'plan.json';status['full_plan']=artifact(full_plan);publish()
        full=read(full_plan)
        assert len(full['jobs'])==9 and full['budget']['samples']==1413
        stage('full_sampling',[python,str(ROOT/'scripts/run_publication_frozen_copy_full.py'),'execute','--plan',str(full_plan),'--run',str(full_run)],full['budget']['absolute_seconds']+300)
        stage('full_delivery',[python,str(ROOT/'scripts/observe_publication_frozen_copy_full.py'),'--plan',str(full_plan),'--run',str(full_run),'--output',str(full_delivery)],1200)
        assert read(Path(full['analysis_directory'])/'completion_delivery.json')['status']=='passed'
        status.update(status='completed',phase='completed',training_delivery=artifact(Path(plan['analysis_directory'])/'completion_observer.json'),
            full_delivery=artifact(Path(full['analysis_directory'])/'completion_delivery.json'),candidate_automatically_adopted=False)
        publish()
    except BaseException as error:
        status.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)));publish();raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();execute(args.plan.resolve(),args.output.resolve())
