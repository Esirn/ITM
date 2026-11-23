import numpy as np
import torch
from itm.models.publication_imuposer import head_features,masked_pose_loss,pose_metrics


def test_official_scaling_selects_only_head_without_zscore_or_caption():
    acceleration=np.zeros((5,6,3),np.float32);acceleration[:,4]=30
    orientation=np.tile(np.eye(3,dtype=np.float32),(5,6,1,1))
    result=head_features(acceleration,orientation)
    np.testing.assert_array_equal(result[:,:3],1)
    np.testing.assert_array_equal(result[:,3:],orientation[:,4].reshape(5,9))
    acceleration[:,:4]=10000
    np.testing.assert_array_equal(head_features(acceleration,orientation),result)


def test_clip_equal_weight_and_padding_exclusion_with_gradient():
    class Math:
        def r6d_to_rotation_matrix(self,x):return x[:,:72].reshape(-1,24,3)[:,:,None,:].expand(-1,-1,3,-1)
    class Body:
        def forward_kinematics(self,x):return None,x[:,:,0]
    pred=torch.ones((2,4,144),requires_grad=True)
    with torch.no_grad():pred[0,1:]=float('nan');pred[1]=2
    target=torch.zeros_like(pred);joints=torch.zeros((2,4,24,3))
    loss,pose,joint=masked_pose_loss(pred,target,joints,torch.tensor([1,4]),Math(),Body())
    assert pose.item()==2.5 and joint.item()==2.5 and loss.item()==5
    loss.backward();assert torch.isfinite(pred.grad).all() and not pred.grad[0,1:].count_nonzero()


def test_pose_metrics_ignore_root_translation_and_do_not_fill_world_scores():
    rng=np.random.RandomState(23);gt=rng.randn(6,22,3);pred=gt.copy()
    pred+=np.arange(6)[:,None,None]*np.array([2.,3.,-1.])
    result=pose_metrics(pred,gt)
    assert result['root_relative_MPJPE_m']<1e-14 and result['observed_relative_position_mean_m']<1e-14
    for key in ['global_MPJPE_m','head_or_wrists_position_joint_proxy_m','root_path_RMSE_m','FID_fullbody','matching_score']:
        assert result[key] is None
