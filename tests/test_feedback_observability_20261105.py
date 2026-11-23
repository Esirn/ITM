"""Supplementary observability checks; frozen experiment source is untouched."""
import numpy as np
import torch
from itm.models.inertial_sampling_feedback_20261105 import InertialPredictionFeedback,apply_world_displacement
from itm.models.inertial_observation_control import decode_humanml263_functional


def case():
    t=np.arange(61)/20;f=torch.zeros((61,263),dtype=torch.float64)
    f[:,3]=1.;f[:,46:49]=torch.tensor([0.,1.6,0.],dtype=torch.float64)
    d=torch.zeros((61,3),dtype=torch.float64);d[:,1]=torch.from_numpy(.3*np.sin(3*t))
    return t,apply_world_displacement(f,d,mode='translation')


def controller(t):
    return InertialPredictionFeedback(timestamps=t,orientation=np.broadcast_to(np.eye(3),(len(t),3,3)),
        acceleration=np.zeros((len(t),3)),lever=[0,.2,0],mean=np.zeros(263),std=np.ones(263),
        mode='translation',device='cpu',tolerance_m_s2=1.098393341)


def test_valid_zero_acceleration_still_corrects_a_moving_prediction():
    t,f=case();c=controller(t);c(f.T[None,:,None],50)
    assert c.trace[0]['applied']
    assert c.trace[0]['after_RMSE_m_s2']<c.trace[0]['before_RMSE_m_s2']


def test_feedback_does_not_invent_true_initial_velocity():
    t,f=case();velocity=torch.tensor([.7,-.1,.2],dtype=f.dtype)
    shift=torch.from_numpy(t)[:,None]*velocity
    shifted=apply_world_displacement(f,shift,mode='translation')
    a=controller(t)(f.T[None,:,None],0)[0,:,0].T
    b=controller(t)(shifted.T[None,:,None],0)[0,:,0].T
    expected=shift[:,None].expand(-1,22,-1)
    torch.testing.assert_close(decode_humanml263_functional(b)-decode_humanml263_functional(a),expected,atol=1e-10,rtol=0)
