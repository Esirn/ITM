import json
from pathlib import Path
import subprocess
import pytest
import run_frozen_copy_pipeline as pipeline


def setup(monkeypatch,tmp_path,fail=None,timeout=False):
    monkeypatch.setattr(pipeline,'ROOT',tmp_path)
    policy=tmp_path/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json'
    policy.parent.mkdir(parents=True);policy.write_text('{"authorized":true}')
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(
        stage='formal',expected_artifacts=[],queue_budget=dict(absolute_seconds=20),
        analysis_directory=str(tmp_path/'outputs/itm_rework/analysis/publication-frozen-copy-formal-20261016-v1'))))
    calls=[];signals=[]
    class Child:
        pid=98765
        def __init__(self,command,**kwargs):
            self.command=command;self.name=Path(command[1]).name
            self.action=command[2] if len(command)>2 else ''
            self.timed_out=False;calls.append((self.name,self.action))
            kwargs['stdout'].write('CPU pipeline test fixture\n')
        def wait(self,timeout=None):
            if self.name==fail:return 1
            if timeout is not None and timeout<11 and not self.timed_out and fail=='timeout':
                self.timed_out=True;raise subprocess.TimeoutExpired(self.command,timeout)
            if self.name=='analyze_publication_frozen_copy_v2.py':
                p=tmp_path/'outputs/itm_rework/analysis/publication-frozen-copy-formal-20261016-v1/completion_observer.json'
                p.parent.mkdir(parents=True);p.write_text('{"status":"completed"}')
            if self.name=='run_publication_frozen_copy_full.py' and self.action=='prepare':
                assert (tmp_path/'outputs/itm_rework/analysis/publication-frozen-copy-formal-20261016-v1/completion_observer.json').exists()
                p=tmp_path/'docs/itm_rework/protocol/publication_frozen_copy_full_20261016_v1/plan.json'
                p.parent.mkdir(parents=True);p.write_text(json.dumps(dict(jobs=[{}]*9,budget=dict(samples=1413,absolute_seconds=20),analysis_directory=str(tmp_path/'full'))))
            if self.name=='observe_publication_frozen_copy_full.py':
                p=tmp_path/'full/completion_delivery.json';p.parent.mkdir(parents=True);p.write_text('{"status":"passed"}')
            return 0
        def poll(self):return None if fail=='timeout' and self.timed_out else 0
    monkeypatch.setattr(pipeline.subprocess,'Popen',Child)
    monkeypatch.setattr(pipeline.os,'killpg',lambda pid,sig:signals.append((pid,sig)))
    return plan,calls,signals


def test_training_delivery_must_precede_full_protocol_and_sampling(monkeypatch,tmp_path):
    plan,calls,_=setup(monkeypatch,tmp_path);output=tmp_path/'pipeline'
    pipeline.execute(plan,output);status=json.loads((output/'status.json').read_text())
    assert status['status']=='completed' and status['candidate_automatically_adopted'] is False
    assert [s['phase'] for s in status['stages']]==['training','training_delivery','freeze_full_protocol','full_sampling','full_delivery']
    assert len(calls)==5


def test_delivery_failure_stops_without_sampling_or_retry(monkeypatch,tmp_path):
    plan,calls,_=setup(monkeypatch,tmp_path,fail='analyze_publication_frozen_copy_v2.py')
    with pytest.raises(RuntimeError):pipeline.execute(plan,tmp_path/'pipeline')
    status=json.loads((tmp_path/'pipeline/status.json').read_text())
    assert status['status']=='failed' and len(calls)==2
    assert all(name!='run_publication_frozen_copy_full.py' for name,_ in calls)
