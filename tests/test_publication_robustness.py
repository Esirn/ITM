import numpy as np
from publication_robustness import perturb


def fixture():
    n=50;R=np.broadcast_to(np.eye(3,dtype=np.float32),(n,6,3,3)).copy()
    a=np.ones((n,6,3),np.float32);imu=np.concatenate([a,R.reshape(n,6,9)],axis=-1)
    item=dict(imu=imu,acceleration=a,orientation=R,timestamps=np.arange(n,dtype=np.float32)/20)
    norm=dict(acceleration_std=np.ones((6,3)).tolist())
    return item,norm


def test_noise_is_addressed_in_physical_units_and_only_acceleration_changes():
    item,norm=fixture();a,info=perturb(item,'acc_noise','sourceA',norm);b,_=perturb(item,'acc_noise','sourceA',norm);c,_=perturb(item,'acc_noise','sourceB',norm)
    np.testing.assert_array_equal(a['imu'],b['imu']);assert not np.array_equal(a['imu'],c['imu'])
    np.testing.assert_array_equal(a['imu'][:,:,3:],item['imu'][:,:,3:]);assert info['physical_noise_standard_deviation_m_s2']==.1


def test_mounting_rotation_is_right_multiplicative_and_keeps_acceleration():
    item,norm=fixture();a,info=perturb(item,'mount_rotation','sourceA',norm)
    np.testing.assert_array_equal(a['imu'][:,:,:3],item['imu'][:,:,:3])
    R=a['imu'][:,4,3:].reshape(-1,3,3)
    np.testing.assert_allclose(np.linalg.det(R),1,atol=1e-6)
    assert np.isclose(np.rad2deg(np.arccos((np.trace(R[0])-1)/2)),10,atol=1e-4)
    assert info['origin_unchanged'] and not info['extrinsic_compensation_applied']


def test_missing_interval_does_not_shorten_or_retime_and_ignores_invalid_values():
    import torch
    from itm.models.mdm_imu_control import MDMIMUControlConfig,make_imu_control_encoder
    item,norm=fixture();a,info=perturb(item,'middle_gap','sourceA',norm)
    assert info['missing_frame_slice']==[20,30] and len(a['imu'])==50
    np.testing.assert_array_equal(a['timestamps'],item['timestamps']);np.testing.assert_array_equal(a['imu'],item['imu'])
    torch.set_num_threads(1);torch.manual_seed(99)
    encoder=make_imu_control_encoder(MDMIMUControlConfig(latent_dim=32,encoder_heads=4,encoder_layers=1,dropout=0,
        encoder_variant='ordered_concat',null_mode='strict',time_encoding='physical_sinusoidal'));encoder.eval()
    mask=torch.from_numpy(a['sensor_mask'][None]);valid=torch.from_numpy(a['imu_valid'][None]);imu=torch.from_numpy(a['imu'][None])
    modified=imu.clone();modified[:,20:30]=float('nan')
    with torch.inference_mode():
        x,p=encoder(imu,mask,valid,timestamps=torch.from_numpy(a['timestamps'][None]),return_presence=True)
        y,q=encoder(modified,mask,valid,timestamps=torch.from_numpy(a['timestamps'][None]),return_presence=True)
    torch.testing.assert_close(x,y,rtol=0,atol=0);assert p.item() and q.item()
    assert torch.count_nonzero(x[:,20:30]).item()==0
