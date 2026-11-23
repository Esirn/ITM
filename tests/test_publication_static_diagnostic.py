import numpy as np
from publication_static_diagnostic_metrics import signal, motion_metrics, uniform_translation


def test_physical_zero_and_missing_are_distinct_and_keep_rotations():
    x=np.zeros((8,6,12),np.float32);x[:,:,:3]=2.;x[:,:,3:]=np.eye(3).reshape(9)
    ref=x.copy();ref[:,:,:3]=-.3
    item=dict(imu=x,reference=ref,timestamps=np.arange(8,dtype=np.float32)/20)
    static=signal(item,'physical_static');missing=signal(item,'missing');turning=signal(item,'zero_acc_orientation')
    assert static['sensor_mask'][4] and not missing['sensor_mask'].any()
    np.testing.assert_array_equal(static['imu'],ref)
    np.testing.assert_array_equal(turning['imu'][:,:,3:],x[:,:,3:])
    np.testing.assert_array_equal(turning['imu'][:,:,:3],ref[:,:,:3])
    np.testing.assert_array_equal(item['imu'],x)
    assert np.all(static['imu'][:,:,:3]!=0)  # physical zero need not be normalized zero


def test_uniform_velocity_has_same_acceleration_and_metrics_have_no_gt_error():
    rng=np.random.default_rng(9);p=rng.normal(size=(20,22,3));p[:,:,1]+=2
    moved,proof=uniform_translation(p,np.arange(20)/20)
    assert proof['finite_difference_acceleration_max_error_m_s2']<1e-9
    np.testing.assert_allclose(moved-p,np.broadcast_to((np.arange(20)/40)[:,None,None]*np.array([1,0,0]),p.shape),atol=1e-15)
    metrics=motion_metrics(p)
    assert 'head_world_speed_RMS_m_s' in metrics
    assert not any('error' in k or 'MPJPE' in k or 'GT_' in k for k in metrics)
