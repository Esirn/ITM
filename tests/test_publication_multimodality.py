import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from publication_multimodality_metrics import pairwise_embedding_distance, joint_variation, bootstrap_means


def test_distinct_pairs_and_condition_axis():
    # Three repeats at 0,2,5: distances2,5,3; embedding dimension is not a repeat.
    value = np.array([[0., 0.], [2., 0.], [5., 0.]])
    assert pairwise_embedding_distance(value) == pytest.approx(10/3)
    assert pairwise_embedding_distance(np.zeros((10, 512))) == 0
    with pytest.raises(ValueError): pairwise_embedding_distance(value[None])
    assert bootstrap_means(np.ones(32)*3) == [3., 3.]


def test_joint_spread_separates_head_body_and_root():
    motion = np.zeros((10, 4, 22, 3)); motion[:, :, :, 0] = np.arange(10)[:, None, None]
    value = joint_variation(motion)
    assert value['head_relative_spread_RMS_m'] == 0
    assert value['unobserved_relative_spread_RMS_m'] == 0
    assert value['root_translation_spread_RMS_m'] > 0
    motion[:, :, 20, 1] = np.arange(10)[:, None]
    assert joint_variation(motion)['unobserved_relative_spread_RMS_m'] > 0
    assert joint_variation(motion)['head_relative_spread_RMS_m'] == 0
