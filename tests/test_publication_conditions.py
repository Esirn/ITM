import numpy as np
import pytest
from publication_condition_metrics import donor_map,alter_inputs,aggregate_conditions


def test_donors_are_independent_equal_length_derangement_with_singleton_denominator():
    rows=[dict(motion_id=str(i),frames=60 if i<3 else 70,source_group_id=str(i)) for i in range(4)]
    mapping,excluded=donor_map(rows)
    assert set(mapping)==set(mapping.values())=={'0','1','2'} and excluded==['3']
    assert all(a!=b for a,b in mapping.items())
    assert donor_map(rows)==donor_map(list(reversed(rows)))


def fixture(value=1.,frames=5):
    return dict(imu=np.full((frames,6,12),value),timestamps=np.arange(frames)/20,text='target caption',motion=np.zeros((frames,263)))


def test_mismatch_changes_only_observed_slot_and_preserves_text_time():
    item,donor=fixture(),fixture(7.)
    result,flags=alter_inputs(item,'imu_mismatch',donor)
    np.testing.assert_array_equal(result['imu'][:,4],7)
    np.testing.assert_array_equal(result['imu'][:,:4],item['imu'][:,:4])
    np.testing.assert_array_equal(item['imu'],1)
    assert result['text']==item['text'] and result['timestamps'] is item['timestamps']
    assert flags==dict(text_present=True,imu_present=True)
    with pytest.raises(ValueError):alter_inputs(item,'imu_mismatch',fixture(7.,6))


def test_text_off_is_presence_intervention_not_caption_replacement():
    item=fixture();result,flags=alter_inputs(item,'text_off')
    assert result['text']==item['text'] and result['imu'] is item['imu']
    assert flags==dict(text_present=False,imu_present=True)


def test_reused_baseline_not_counted_as_training_seeds():
    rows=[dict(condition='imu_off',training_seed=None,common_metrics={'m':dict(mean=float(i))}) for i in range(3)]
    rows.extend(dict(condition='paired',training_seed=s,common_metrics={'m':dict(mean=1.)}) for s in (12,13,14))
    result=aggregate_conditions(rows)
    assert result['imu_off']['m']['valid_training_seeds']==0
    assert result['paired']['m']['valid_training_seeds']==3
