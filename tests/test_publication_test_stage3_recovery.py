"""Recovery cannot repeat completed jobs or hide a changed interrupted sample."""
import numpy as np
import pytest
from recover_publication_test_stage3_20261022 import partition, parity


def test_only_exact_unique_completed_prefix_is_reused():
    jobs=[dict(id=f'job-{i}') for i in range(112)]
    remaining=partition(jobs,[j['id'] for j in jobs[:63]])
    assert len(remaining)==49 and remaining[0]['id']=='job-63'
    assert {j['id'] for j in remaining}.isdisjoint(j['id'] for j in jobs[:63])
    for invalid in [['job-1'],['job-0','job-0'],['job-0','job-2']]:
        with pytest.raises(ValueError):partition(jobs,invalid)


def test_interrupted_replay_checks_features_and_motion(tmp_path):
    a,b=tmp_path/'a.npz',tmp_path/'b.npz'
    data=dict(normalized_humanml263=np.zeros((1,263,1,3),np.float32),motion=np.zeros((1,3,22,3),np.float32),frame_mask=np.ones((1,3),bool))
    np.savez_compressed(a,**data);np.savez_compressed(b,**data);parity(a,b)
    changed={k:v.copy() for k,v in data.items()};changed['normalized_humanml263'][0,0,0,0]=1e-7
    np.savez_compressed(b,**changed)
    with pytest.raises(AssertionError):parity(a,b)
    changed={k:v.copy() for k,v in data.items()};changed['motion'][0,0,0,0]=1e-7
    np.savez_compressed(b,**changed)
    with pytest.raises(AssertionError):parity(a,b)
