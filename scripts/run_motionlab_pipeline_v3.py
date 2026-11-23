#!/usr/bin/env python3
"""Probe -> independent delivery -> fresh formal training -> delivery, bounded."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from itm.models.mdm_correction import ROOT,read,verify,artifact
from run_expanded_canonical_training import write


def execute(probe_plan,output):
    if output.exists():raise FileExistsError(output)
    plan=read(probe_plan);assert plan['stage']=='probe' and read(ROOT/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json')['authorized']
    for a in plan['expected_artifacts']:verify(a)
    output.mkdir(parents=True);start=time.monotonic();deadline=start+50400
    status=dict(status='running',phase='prepared',probe_plan=artifact(probe_plan),absolute_budget_seconds=50400,first_failure_stop=True,automatic_failure_retry=False,stages=[])
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src')+':'+str(ROOT/'scripts'),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    runner=str(ROOT/'scripts/run_publication_motionlab_v3.py');observer=str(ROOT/'scripts/observe_publication_motionlab_v3.py');python=sys.executable
    def publish():
        status['elapsed_seconds']=time.monotonic()-start;write(output/'status.json',status)
    def stage(name,command,limit):
        before=time.monotonic();remaining=min(limit,deadline-before)
        if remaining<=0:raise TimeoutError('MotionLab pipeline deadline')
        status['phase']=name;publish();print(name,'started',flush=True)
        with (output/(name+'.log')).open('x') as log:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            status['active_process']=dict(pid=child.pid,command=command);publish()
            try:
                code=child.wait(timeout=remaining)
                if code:raise RuntimeError(name+' exited '+str(code))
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
        status['stages'].append(dict(phase=name,status='completed',elapsed_seconds=time.monotonic()-before,log=artifact(output/(name+'.log'))));status.pop('active_process',None);publish()
    publish()
    try:
        for mode in ('probe','formal'):
            protocol=ROOT/f'docs/itm_rework/protocol/publication_motionlab_{mode}_20261017_v3'
            path=probe_plan if mode=='probe' else protocol/'plan.json'
            run=ROOT/f'outputs/itm_rework/method/publication_motionlab_{mode}_authorized_20261017_v3'
            delivery=ROOT/f'outputs/itm_rework/protocol/publication_motionlab_{mode}_delivery_20261017_v3'
            if mode=='formal':
                stage('prepare_formal',[python,runner,'prepare','--stage','formal','--output',str(protocol)],1200)
                status['formal_plan']=artifact(path);publish()
            current=read(path)
            stage(mode,[python,runner,'execute','--plan',str(path),'--run',str(run)],current['budget']['absolute_seconds']+300)
            stage(mode+'_delivery',[python,observer,'--plan',str(path),'--run',str(run),'--output',str(delivery)],1800)
            receipt=Path(current['analysis_directory'])/'completion_delivery.json';assert read(receipt)['status']=='passed'
            status[mode+'_delivery']=artifact(receipt);publish()
        status.update(status='completed',phase='completed');publish()
    except BaseException as error:
        status.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)));publish();raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();execute(a.plan.resolve(),a.output.resolve())
