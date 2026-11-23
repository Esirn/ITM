import numpy as np
import pytest
from generation_insights_metrics import fid_components,fit_gt_pca,temporal_signals


def test_fid_decomposition_has_no_per_clip_fid():
    rng=np.random.RandomState(3);a=rng.normal(size=(45,9));b=a+.2
    values=fid_components(a,b)
    assert values['total']==pytest.approx(values['mean_shift']+values['covariance_shift'],abs=1e-12)
    assert values['mean_shift']==pytest.approx(.2**2*9,abs=1e-12)
    assert values['covariance_shift']==pytest.approx(0,abs=1e-10)


def test_pca_is_fit_to_gt_and_preserves_source_order():
    rng=np.random.RandomState(1);gt=rng.normal(size=(50,9));center,axes,variance=fit_gt_pca(gt)
    np.testing.assert_allclose(axes@axes.T,np.eye(2),atol=1e-12)
    assert 0<variance.sum()<=1
    projected=(gt-center)@axes.T
    np.testing.assert_allclose(projected[7],(gt[7]-center)@axes.T)
    np.testing.assert_allclose(((gt+2)-center)@axes.T-projected,np.broadcast_to(2*np.ones(9)@axes.T,projected.shape))


def test_height_peaks_are_descriptive_not_action_counts():
    motion=np.zeros((80,22,3));motion[:,8,1]=np.exp(-np.square((np.arange(80)-25)/5))
    result=temporal_signals(motion,motion)
    assert result['diagnostics']['right_ankle']['height_peak_candidate_frames']==[25]
    assert result['diagnostics']['right_ankle']['height_RMSE_m']==0
    assert result['diagnostics']['right_ankle']['maximum_height_time_s']==1.25
    assert result['diagnostics']['pelvis']['first_half_GT_depth_crossing_s'] is None


def test_delay_stays_in_original_time_coordinates():
    gt=np.zeros((80,22,3));gt[:,8,1]=np.exp(-np.square((np.arange(80)-25)/5))
    pred=gt.copy();pred[:,8,1]=np.exp(-np.square((np.arange(80)-35)/5))
    result=temporal_signals(pred,gt)
    assert result['diagnostics']['right_ankle']['maximum_height_time_error_s']==.5
    assert result['diagnostics']['right_ankle']['height_RMSE_m']>0
