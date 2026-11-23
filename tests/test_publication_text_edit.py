import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from publication_text_edit_metrics import edit_displacement, edit_metrics, text_preference


def test_text_choice_and_margin_are_target_specific():
    text = np.array([[0., 0.], [2., 0.], [5., 0.]])
    assert text_preference([2.1, 0], text, 1)['three_caption_target_preferred'] == 1
    assert text_preference([2.1, 0], text, 0)['three_caption_margin'] < 0
    assert text_preference([2.1, 0], text, 1)['matching_score'] == pytest.approx(.1)


def test_edited_body_gt_is_excluded_and_translation_is_separate():
    p = np.zeros((20, 22, 3)); p[:, 16, 0] = -.2; p[:, 17, 0] = .2
    gt = p.copy(); gt[:, 20, 1] = 100
    a, b = edit_metrics(p, p), edit_metrics(p, gt)
    assert a == b
    assert 'root_relative_MPJPE_m' not in a and 'GT_contact_coverage' not in a
    shifted = p+np.array([4., 0., 3.])
    assert edit_displacement(p, shifted)['arm_relative_edit_RMS_m'] < 1e-14
    shifted[:, 20, 1] += 1
    assert edit_displacement(p, shifted)['arm_relative_edit_RMS_m'] > 0
    assert edit_displacement(p, shifted)['head_relative_edit_RMS_m'] < 1e-14
