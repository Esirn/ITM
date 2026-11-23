import pytest
from publication_sensor_result_summary import aggregate, ARMS


def fixture():
    return [dict(arm=arm, training_seed=seed, sampling_seed=sample,
        metrics={'x': {'mean': float((seed or 20261012)-20261012+sample-20261112)}})
        for arm in ARMS for seed in ([None] if arm == 'MDM' else [20261012, 20261013, 20261014])
        for sample in [20261112, 20261113, 20261114]]


def test_all_sensor_configurations_and_seed_nesting():
    result = aggregate(fixture())
    assert tuple(result) == ARMS
    assert result['head']['x']['mean'] == 2
    assert result['head']['x']['training_seed_std'] == 1
    assert result['MDM']['x']['mean'] == 1
    assert result['MDM']['x']['training_seed_std'] is None
    assert result['head_wrists']['x']['valid_training_seeds'] == 3


def test_incomplete_arms_and_repeats_rejected():
    for rows in [fixture()[:-1], [p for p in fixture() if p['arm'] != 'wrists']]:
        with pytest.raises(ValueError):
            aggregate(rows)
