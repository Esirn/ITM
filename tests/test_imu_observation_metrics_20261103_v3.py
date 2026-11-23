import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from imu_observation_metrics_20261103_v3 import reconstruct_acceleration,acceleration_metrics,orientation_angles_deg,OPERATORS


def test_bridge_preserves_unobservable_position_and_velocity():
    t=np.arange(81)/20.;r=np.broadcast_to(np.eye(3),(len(t),3,3)).copy()
    p=np.column_stack([np.sin(t),np.cos(t),t*t]);affine=np.array([3.,-1.,2.])+t[:,None]*np.array([.3,.4,-.2])
    for op in OPERATORS:
        a,mask=reconstruct_acceleration(p,r,t,[0,.2,0],op)
        b,other=reconstruct_acceleration(p+affine,r,t,[0,.2,0],op)
        np.testing.assert_array_equal(mask,other)
        np.testing.assert_allclose(a[mask],b[mask],atol=2e-10,rtol=0)


def test_rotating_mount_has_acceleration_without_joint_translation():
    t=np.arange(121)/20.;r=Rotation.from_rotvec(np.column_stack([t*0,t*2*np.pi,t*0])).as_matrix()
    a,mask=reconstruct_acceleration(np.zeros((len(t),3)),r,t,[.1,0,0],'joint_cubic_slerp30')
    assert np.sqrt(np.square(a[mask]).sum(-1).mean())>3


def test_frame_and_sequence_failures_are_distinct_and_no_fake_orientation_score():
    p=np.zeros((100,3));p[50,0]=2.;g=np.zeros_like(p);m,e=acceleration_metrics(p,g,np.ones(100,bool),[1.])
    assert m['curve'][0]['frame_failure_fraction']==.01
    assert m['curve'][0]['clip_failure_P95']==0 and m['curve'][0]['clip_failure_any']==1
    assert m['orientation_error_deg'] is None and m['full_IMU_success'] is None


def test_orientation_wrap_and_missing_input_guard():
    r=Rotation.from_euler('y',[179.],degrees=True).as_matrix();s=Rotation.from_euler('y',[-179.],degrees=True).as_matrix()
    np.testing.assert_allclose(orientation_angles_deg(r,s),[2.],atol=1e-10)
    t=np.arange(21)/20.;rr=np.broadcast_to(np.eye(3),(21,3,3));valid=np.ones(21,bool);valid[10]=False
    with pytest.raises(NotImplementedError):reconstruct_acceleration(np.zeros((21,3)),rr,t,[0,.2,0],'native20',frame_mask=valid)


def test_float32_clock_quantization_is_accepted_but_wrong_rate_is_rejected():
    t=(np.arange(196)/20.).astype(np.float32);r=np.broadcast_to(np.eye(3),(len(t),3,3))
    a,valid=reconstruct_acceleration(np.zeros((len(t),3)),r,t,[0,.2,0],'joint_cubic_slerp30')
    np.testing.assert_allclose(a,0.,atol=1e-10)
    assert valid.sum()==len(t)-6
    with pytest.raises(AssertionError):reconstruct_acceleration(np.zeros((len(t),3)),r,t*1.01,[0,.2,0],'joint_cubic_slerp30')
