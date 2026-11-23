import numpy as np
from overnight_control_helpers_20261104 import jobs,conditioning_item,observation,apply_head_orientation,SEEDS
from imu_observation_metrics_20261103_v3 import reconstruct_acceleration


def test_matrix_has_fixed_complete_core_and_optional_third_draw():
    jj=jobs([dict(training_seed=s,checkpoint={}) for s in SEEDS]);assert len(jj)==27
    assert sum(j['sources'] for j in jj)==3753
    assert sum(j['sources'] for j in jj if not j['optional'])==2973
    assert sum(j['optional'] for j in jj)==6
    assert len({j['id'] for j in jj})==27


def test_generation_condition_has_no_GT_motion_and_preserves_static_validity():
    n=41;original=dict(imu=np.zeros((n,6,12),np.float32),reference=np.zeros((n,6,12),np.float32),
        timestamps=np.arange(n)/20.,text='waves',gt=np.ones((n,22,3)))
    result=conditioning_item(original,'paired');assert 'gt' not in result and not result['motion'].any()
    assert result['sensor_mask'][4] and result['motion'].shape==(n,263)


def test_supplied_donor_and_original_reference_answer_different_questions():
    n=81;t=np.arange(n)/20.;r=np.broadcast_to(np.eye(3),(n,6,3,3)).copy();p=np.zeros((n,22,3));p[:,15,1]=np.sin(t*2)
    a,valid=reconstruct_acceleration(p[:,15],r[:,4],t,[0,.2,0],'joint_cubic_slerp30')
    acceleration=np.zeros((n,6,3));acceleration[:,4]=a
    donor=dict(orientation=r,timestamps=t,acceleration=acceleration)
    clean=dict(donor,acceleration=np.zeros_like(acceleration))
    follows=observation(p,donor,[0,.2,0],1.)[0]['RMSE_m_s2'];original=observation(p,clean,[0,.2,0],1.)[0]['RMSE_m_s2']
    assert follows<1e-12 and original>1.


def test_head_orientation_override_changes_only_head_local_rotation():
    from scipy.spatial.transform import Rotation
    n=7;local=np.broadcast_to(np.eye(3),(n,24,3,3)).copy();global_rotation=local.copy()
    target=Rotation.from_euler('y',np.arange(n)*10,degrees=True).as_matrix()
    result=apply_head_orientation(local,global_rotation,target)
    np.testing.assert_allclose(result[:,15],target,atol=1e-12)
    np.testing.assert_array_equal(result[:,[i for i in range(24) if i!=15]],local[:,[i for i in range(24) if i!=15]])
