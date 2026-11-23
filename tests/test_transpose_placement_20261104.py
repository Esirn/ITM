import numpy as np
import pytest
from itm.data.transpose_placement import CONFIGS,VERTICES,ROTATION_JOINTS,UNCHANGED_SLOTS,mask_for,configured,synthesize
from itm.data.standard_imu import synthesize_standard_imu


def test_official_lowerleg_mapping_is_distinct_from_legacy_thighs():
    assert VERTICES==(1961,5424,1176,4662,411,3021)
    assert ROTATION_JOINTS==(18,19,4,5,15,0)
    n=21;t=np.arange(n,dtype=np.float32)/30;v=np.zeros((n,6890,3),np.float32)
    v[:,1176,0]=t*t;v[:,4662,0]=t*t*2
    r=np.broadcast_to(np.eye(3,dtype=np.float32),(n,24,3,3)).copy()
    a,o,_=synthesize(v,r);old=synthesize_standard_imu(v,r,fps=30)
    np.testing.assert_array_equal(a[:,UNCHANGED_SLOTS],old.acceleration[:,UNCHANGED_SLOTS])
    np.testing.assert_array_equal(o[:,UNCHANGED_SLOTS],old.orientation[:,UNCHANGED_SLOTS])
    assert a[6,2,0]>1.9 and a[6,3,0]>3.9 and not old.acceleration[:,2:4].any()


def test_pelvis_is_the_sixth_valid_slot_and_fixed_configuration_denominators():
    assert mask_for('six').all() and mask_for('head_pelvis').tolist()==[False]*4+[True,True]
    assert {k:int(mask_for(k).sum()) for k in CONFIGS}==dict(head=1,head_forearms=3,head_lowerlegs=3,head_pelvis=2,head_forearms_lowerlegs=5,six=6)
    with pytest.raises(ValueError):mask_for('thighs')


def test_generation_payload_excludes_ground_truth_and_static_remains_present():
    n=12;item=dict(imu=np.zeros((n,6,12),np.float32),reference=np.zeros((n,6,12),np.float32),timestamps=np.arange(n)/20,text='stands',motion=np.ones((n,263)),gt=np.ones((n,22,3)))
    result=configured(item,'six',inference=True)
    assert 'gt' not in result and not result['motion'].any() and result['sensor_mask'].all()
