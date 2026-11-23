import numpy as np
import torch
from run_publication_test_direct_20261023 import model_inputs


def test_direct_interface_excludes_gt_and_preserves_time_and_head_mask():
    n=9
    item=dict(imu=np.zeros((n,6,12),np.float32),timestamps=np.arange(n,dtype=np.float32)/20,
              motion=np.full((n,263),np.nan),gt=np.full((n,22,3),np.nan))
    args=model_inputs(item,np.ones(512,np.float32),'cpu')
    assert [tuple(x.shape) for x in args]==[(1,n,6,12),(1,6),(1,n),(1,n),(1,512)]
    assert args[1].tolist()==[[False,False,False,False,True,False]]
    assert args[2].all() and all(torch.isfinite(x).all() for x in args)
    np.testing.assert_array_equal(args[3][0].numpy(),item['timestamps'])
    item['motion']=np.zeros((n,263));item['gt']=np.zeros((n,22,3))
    changed=model_inputs(item,np.ones(512,np.float32),'cpu')
    for a,b in zip(args,changed):torch.testing.assert_close(a,b,atol=0,rtol=0)
