import numpy as np

from run_publication_test_main import make_jobs, pid_for, zipped, result
from publication_head_full_metrics import retrieval_groups, retrieval_scores


def test_every_source_gets_exact_frozen_populations():
    models=[dict(arm='MDM',training_seed=None)]+[
        dict(arm=arm,training_seed=seed) for arm in ['absolute','controlnet'] for seed in [20261012,20261013,20261014]]
    groups=retrieval_groups(512);jobs=make_jobs(models,groups)
    assert [sum(j['stage']==s for j in jobs) for s in [1,2,3,4]]==[48,64,112,112]
    assert len({j['id'] for j in jobs})==336
    coverage={}
    for job in jobs:coverage.setdefault(job['population'],[]).extend(job['indices'])
    assert len(coverage)==21 and all(sorted(v)==list(range(512)) for v in coverage.values())
    assert [j['arm'] for j in jobs[:3]]==['MDM','absolute','controlnet']
    assert all(j['indices']==jobs[0]['indices'] for j in jobs[:3])
    # Retrieval grouping is unchanged by the32-source worker partition.
    rng=np.random.default_rng(4);text=rng.normal(size=(512,16));motion=rng.normal(size=(512,16))
    matching,ranks=retrieval_scores(text,motion,groups)
    for g in groups:
        idx=g['candidates'];a,b=retrieval_scores(text[idx],motion[idx],[dict(candidates=list(range(32)),query_count=32)])
        np.testing.assert_array_equal(a,matching[idx]);np.testing.assert_array_equal(b,ranks[idx])


def test_full_noise_provenance_survives_compression(tmp_path):
    value=dict(caption='保持完整文本',random_plans=[dict(random_plan_id='abc',noise_draws=[dict(step=i,address='x'*64,seed=i*234345) for i in range(1000)])],metrics=dict(error=.123456789012345))
    path=tmp_path/'pass.json.gz';zipped(path,value)
    assert result(path)==value and path.stat().st_size<20000
    assert pid_for('MDM',None,20261112)=='MDM-0-20261112'
