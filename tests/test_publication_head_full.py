import numpy as np
import pytest
from scipy.linalg import sqrtm
from publication_head_full_metrics import retrieval_groups, retrieval_scores, fid_low_rank, seed_aggregate, metric_mean


def test_retrieval_all157_queries_and_last29_have32_candidates():
    groups = retrieval_groups(157)
    assert [g['query_count'] for g in groups] == [32, 32, 32, 32, 29]
    assert sorted(i for g in groups for i in g['candidates'][:g['query_count']]) == list(range(157))
    rng = np.random.RandomState(8)
    x = rng.normal(size=(157, 12))
    score, rank = retrieval_scores(x, x, groups)
    np.testing.assert_array_equal(score, 0)
    np.testing.assert_array_equal(rank, 1)
    with pytest.raises(ValueError):
        retrieval_scores(x, x, groups[:-1])


def test_fid_matches_independent_covariance_formula():
    rng = np.random.RandomState(1)
    a, b = rng.normal(size=(23, 7)), rng.normal(size=(23, 7)) + .2
    c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    reference = np.square(a.mean(0) - b.mean(0)).sum() + np.trace(c1 + c2 - 2 * sqrtm(c1 @ c2))
    assert fid_low_rank(a, b) == pytest.approx(reference, abs=1e-10)
    assert fid_low_rank(a, a) == pytest.approx(0, abs=1e-10)


def test_training_seeds_and_sampling_repeats_are_separate():
    passes = [dict(arm='absolute', training_seed=seed, metrics={'m': {'mean': value}})
              for seed, values in ((12, [1, 2, 3]), (13, [4, 5, 6]), (14, [7, 8, 9])) for value in values]
    passes += [dict(arm='MDM', training_seed=None, metrics={'m': {'mean': value}}) for value in [1, 2, 3]]
    result = seed_aggregate(passes)
    assert result['absolute']['m']['mean'] == 5
    assert result['absolute']['m']['training_seed_std'] == 3
    assert result['absolute']['m']['valid_training_seeds'] == 3
    assert result['MDM']['m']['valid_training_seeds'] == 0
    assert result['MDM']['m']['training_seed_std'] is None
    assert result['MDM']['m']['per_seed'][0]['sampling_repeat_std'] == 1


def test_missing_contact_keeps_valid_denominator():
    result = metric_mean([{'slide': None, 'coverage': 0}, {'slide': 2., 'coverage': .5}])
    assert result['slide'] == dict(mean=2., valid_sources=1, total_sources=2)


def test_matrix_has3297_unique_samples():
    from run_publication_head_full import job_matrix
    jobs = job_matrix()
    assert len(jobs) == 21
    assert len({(j['arm'], j['training_seed'], j['sampling_seed']) for j in jobs}) == 21
    assert sum(157 for _ in jobs) == 3297
    assert sum(j['arm'] == 'MDM' for j in jobs) == 3
