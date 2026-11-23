import json
import pytest
import run_publication_frozen_copy_conditions as runner
from itm.models.mdm_correction import artifact,verify


def test_reused_paired_output_is_candidate_and_imu_off_is_original_mdm(monkeypatch,tmp_path):
    monkeypatch.setattr(runner,'BASE_RUN',tmp_path)
    candidate=tmp_path/'frozen_copy-12-22/artifacts/pass.json'
    candidate.parent.mkdir(parents=True);candidate.write_text('{"arm":"frozen_copy"}')
    mdm=tmp_path/'original-MDM-pass.json';mdm.write_text('{"arm":"MDM"}')
    base=dict(jobs=[dict(id='frozen_copy-12-22',training_seed=12,sampling_seed=22,arm='frozen_copy')],
        reused_passes=[dict(arm='MDM',sampling_seed=22,result=artifact(mdm))])
    assert verify(runner.reference_artifact(base,'paired',12,22))==candidate
    assert verify(runner.reference_artifact(base,'imu_off',None,22))==mdm
    with pytest.raises(ValueError):runner.reference_artifact(base,'text_off',12,22)
    base['jobs'][0]['arm']='absolute'
    with pytest.raises(AssertionError):runner.reference_artifact(base,'paired',12,22)


def test_failed_sampling_never_runs_delivery(monkeypatch,tmp_path):
    import run_frozen_copy_conditions_pipeline as pipeline
    monkeypatch.setattr(pipeline,'ROOT',tmp_path)
    policy=tmp_path/'docs/itm_rework/GPU_EXECUTION_POLICY_20261008.json'
    policy.parent.mkdir(parents=True);policy.write_text('{"authorized":true}')
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(version='publication-frozen-copy-conditions-v1',
        expected_artifacts=[],budget=dict(samples=2340,absolute_seconds=20))))
    calls=[]
    class Child:
        pid=99999
        def __init__(self,command,**kwargs):calls.append(command)
        def wait(self,timeout=None):return 1
        def poll(self):return 1
    monkeypatch.setattr(pipeline.subprocess,'Popen',Child)
    with pytest.raises(RuntimeError):pipeline.execute(plan,tmp_path/'run',tmp_path/'pipeline')
    result=json.loads((tmp_path/'pipeline/status.json').read_text())
    assert result['status']=='failed' and len(calls)==1
    assert 'observe_publication_frozen_copy_conditions.py' not in str(calls)
    assert result['candidate_automatically_adopted'] is False
