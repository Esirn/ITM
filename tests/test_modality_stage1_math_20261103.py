import numpy as np
from modality_stage1_math_20261103 import second_difference_matrix, mount_points, vector_rms, source_summary


def test_acceleration_leaves_initial_position_and_velocity_unobservable():
    t=np.arange(91)/20.;d=second_difference_matrix(len(t),20.)
    p=np.column_stack([np.sin(t),np.cos(t),t*t])
    shifted=p+np.array([1.,2.,3.])+t[:,None]*np.array([.3,-.2,.4])
    np.testing.assert_allclose(d@p,d@shifted,atol=1e-10,rtol=0)
    assert np.linalg.matrix_rank(d)==len(t)-2
    assert np.linalg.norm((shifted[-1]-shifted[0])-(p[-1]-p[0]))>1


def test_rotating_mount_accelerates_with_stationary_joint():
    t=np.arange(121)/60.;a=2*np.pi*t
    r=np.zeros((len(t),3,3));r[:,0,0]=r[:,2,2]=np.cos(a);r[:,0,2]=np.sin(a);r[:,2,0]=-np.sin(a);r[:,1,1]=1
    j=np.zeros((len(t),3));p=mount_points(j,r,[.1,0,0]);d=second_difference_matrix(len(t),60.)
    assert vector_rms(d@j)==0
    np.testing.assert_allclose(vector_rms(d@p),.1*(2*np.pi)**2,rtol=.002)


def test_balanced_source_summary_does_not_count_MDM_three_times():
    def metric(value):
        return dict(observed_relative_position_mean_m=value,matching_score=3.,
            GT_observed_relative_speed_RMS_m_s=.2,observed_relative_speed_RMS_m_s=.2,
            GT_jerk_absolute_m_s3=20.,jerk_absolute_m_s3=20.,floor_penetration_mean_proxy_m=0.)
    rows=[dict(motion_id='x',arm='MDM',metrics=metric(v)) for v in [.1,.2,.3]]
    rows += [dict(motion_id='x',arm='controlnet',metrics=metric(v)) for v in [.1]*9]
    s=source_summary(rows)['x']
    np.testing.assert_allclose(s['control_delta_m'],-.1,atol=1e-12)
    assert not s['flags']['local_pair_error_worse']
