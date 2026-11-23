#!/usr/bin/env python3
"""Bounded candidate condition sampling followed by CPU/browser delivery."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from itm.models.mdm_correction import ROOT,read,verify,artifact
from run_expanded_canonical_training import write


def execute(plan_path,run,output):
    if output.exists() or run.exists():raise FileExistsError('Fresh pipeline and run required')
    plan=read(plan_path)
    assert read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    assert plan['version']=='publication-frozen-copy-conditions-v1' and plan['budget']['samples']==2340
    for a in plan['expected_artifacts']:verify(a)
    output.mkdir(parents=True);start=time.monotonic();deadline=start+plan['budget']['absolute_seconds']+2400
    status=dict(status='running',phase='prepared',plan=artifact(plan_path),first_failure_stop=True,
        automatic_failure_retry=False,stages=[],candidate_automatically_adopted=False)
    def publish():
        status['elapsed_seconds']=time.monotonic()-start;write(output/'status.json',status)
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    delivery=ROOT/'outputs/itm_rework/protocol/publication_frozen_copy_conditions_delivery_20261016_v1'
    commands=[('sampling',[sys.executable,str(ROOT/'scripts/run_publication_frozen_copy_conditions.py'),'execute','--plan',str(plan_path),'--run',str(run)],plan['budget']['absolute_seconds']+300),
              ('delivery',[sys.executable,str(ROOT/'scripts/observe_publication_frozen_copy_conditions.py'),'--plan',str(plan_path),'--run',str(run),'--output',str(delivery)],1800)]
    publish()
    try:
        for phase,command,limit in commands:
            status['phase']=phase;publish();before=time.monotonic();remaining=min(limit,deadline-before)
            if remaining<=0:raise TimeoutError('Pipeline deadline')
            with (output/(phase+'.log')).open('x') as log:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                status['active_process']=dict(pid=child.pid,command=command);publish()
                try:
                    code=child.wait(timeout=remaining)
                    if code:raise RuntimeError(phase+' exited '+str(code))
                except BaseException:
                    if child.poll() is None:
                        try:os.killpg(child.pid,signal.SIGTERM)
                        except ProcessLookupError:pass
                        try:child.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            try:os.killpg(child.pid,signal.SIGKILL)
                            except ProcessLookupError:pass
                            child.wait()
                    raise
            status['stages'].append(dict(phase=phase,status='completed',elapsed_seconds=time.monotonic()-before,log=artifact(output/(phase+'.log'))))
            status.pop('active_process',None);publish();print(phase,'completed',flush=True)
        receipt=Path(plan['analysis_directory'])/'completion_delivery.json'
        assert read(receipt)['status']=='passed'
        status.update(status='completed',phase='completed',delivery=artifact(receipt));publish()
    except BaseException as error:
        status.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)));publish();raise


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('plan','run','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();execute(a.plan.resolve(),a.run.resolve(),a.output.resolve())
