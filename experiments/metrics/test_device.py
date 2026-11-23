import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from device import check_stream,orientation_errors

def test_known_world_rotation_and_irregular_time():
    t=np.array([0,.1,.35])
    r=Rotation.from_rotvec(np.column_stack([t*0,t*0,t*2])).as_matrix()
    ident=np.tile(np.eye(3),(3,1,1))
    result=orientation_errors(r,ident,t)
    assert result['angular_velocity_rmse_rad_s']==pytest.approx(2)
    assert result['orientation_mean_deg']==pytest.approx(np.rad2deg(2*t).mean())
    for bad in [r[:, :, ::-1],np.zeros_like(r)]:
        with pytest.raises(ValueError):check_stream(dict(time_s=t,segment_to_world=bad,world_linear_acceleration_m_s2=np.zeros((3,3))))
    with pytest.raises(ValueError):orientation_errors(r,r,t[::-1])
