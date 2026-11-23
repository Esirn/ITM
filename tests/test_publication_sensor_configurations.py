import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from publication_sensor_metrics import SLOTS,with_sensor_config,sensor_metrics


def test_input_selection_preserves_arrays_and_declares_actual_slots():
    item=dict(imu=np.arange(3*6*12).reshape(3,6,12),timestamps=np.arange(3)/20)
    for config,slots in SLOTS.items():
        result=with_sensor_config(item,config)
        assert result['imu'] is item['imu'] and result['timestamps'] is item['timestamps']
        assert np.flatnonzero(result['sensor_mask']).tolist()==slots
    assert 'sensor_mask' not in item


def test_fixed_joint_columns_do_not_reward_unobserved_motion_shrinkage():
    gt=np.zeros((5,22,3));motion=gt.copy();motion[:,20,0]=.2;motion[:,21,0]=.4;motion[:,15,1]=.1
    values=sensor_metrics(motion,gt)
    assert values['head_observed_relative_position_mean_m']==pytest.approx(.1)
    assert values['wrists_observed_relative_position_mean_m']==pytest.approx(.3)
    shifted=motion+np.array([1.,0.,2.]);other=sensor_metrics(shifted,gt)
    assert other['wrists_observed_relative_position_mean_m']==pytest.approx(.3)
    assert other['head_world_position_mean_m']>values['head_world_position_mean_m']


def test_inactive_slots_cannot_affect_control_including_nan():
    import torch
    from itm.models.mdm_imu_control import MDMIMUControlConfig,make_imu_control_encoder
    torch.set_num_threads(1);torch.manual_seed(123)
    encoder=make_imu_control_encoder(MDMIMUControlConfig(latent_dim=32,encoder_heads=4,encoder_layers=1,
        dropout=0,imu_drop_probability=0,encoder_variant='ordered_concat',null_mode='strict',time_encoding='physical_sinusoidal'))
    encoder.eval();imu=torch.randn(1,8,6,12);frame=torch.ones(1,8,dtype=torch.bool);time=torch.arange(8)[None]/20
    for config,slots in SLOTS.items():
        mask=torch.zeros(1,6,dtype=torch.bool);mask[:,slots]=True
        altered=imu.clone();altered[:,:,~mask[0]]=float('nan')
        with torch.no_grad():
            a=encoder(imu,mask,frame,timestamps=time);b=encoder(altered,mask,frame,timestamps=time)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
