import pytest
from publication_frozen_copy_full_metrics import seed_aggregate
from run_publication_frozen_copy_full import job_matrix


def test_nine_new_jobs_and_independent_seed_sampling_accounting():
    jobs=job_matrix()
    assert len(jobs)==9 and len({(j['training_seed'],j['sampling_seed']) for j in jobs})==9
    assert {j['arm'] for j in jobs}=={'frozen_copy'}
    rows=[dict(arm='frozen_copy',training_seed=s,metrics={'m':{'mean':v}})
          for s,values in ((12,[1,2,3]),(13,[4,5,6]),(14,[7,8,9])) for v in values]
    rows += [dict(arm='controlnet',training_seed=12,metrics={'m':{'mean':9.}}),
             dict(arm='MDM',training_seed=None,metrics={'m':{'mean':2.}})]
    result=seed_aggregate(rows)
    assert result['frozen_copy']['m']['mean']==5 and result['frozen_copy']['m']['training_seed_std']==3
    assert result['frozen_copy']['m']['valid_training_seeds']==3 and result['frozen_copy']['m']['sampling_repeats']==9
    assert result['MDM']['m']['valid_training_seeds']==0 and result['MDM']['m']['training_seed_std'] is None
    assert result['controlnet']['m']['mean']==9
    assert 157*len(jobs)==1413 and 157*(21+len(jobs))==4710
