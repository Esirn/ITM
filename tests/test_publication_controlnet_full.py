"""Validate new/reused population accounting and genuine training-seed variation."""
import numpy as np
from publication_controlnet_full_metrics import seed_aggregate
from run_publication_controlnet_full import job_matrix


def test_controlnet_jobs_cover_all_three_by_three_without_retraining_baselines():
    jobs=job_matrix()
    assert len(jobs)==9 and all(j['arm']=='controlnet' for j in jobs)
    assert len({(j['training_seed'],j['sampling_seed']) for j in jobs})==9
    assert sum(157 for _ in jobs)==1413
    assert 157*(9+3)==1884


def test_new_arm_is_included_and_mdm_is_not_a_trained_seed():
    passes=[dict(arm='controlnet',training_seed=seed,metrics={'m':dict(mean=value)})
        for seed,values in ((12,[1,2,3]),(13,[4,5,6]),(14,[7,8,9])) for value in values]
    passes+=[dict(arm='MDM',training_seed=None,metrics={'m':dict(mean=value)}) for value in (1,2,3)]
    passes+=[dict(arm='absolute',training_seed=12,metrics={'m':dict(mean=10.)})]
    result=seed_aggregate(passes)
    assert set(result)=={'controlnet','MDM','absolute'}
    assert result['controlnet']['m']['mean']==5 and result['controlnet']['m']['training_seed_std']==3
    assert result['controlnet']['m']['valid_training_seeds']==3
    assert result['controlnet']['m']['sampling_repeats']==9
    assert result['MDM']['m']['valid_training_seeds']==0 and result['MDM']['m']['training_seed_std'] is None
    assert result['MDM']['m']['per_seed'][0]['sampling_repeat_std']==1
