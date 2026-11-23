import numpy as np
import pytest
import torch
from itm.models.inertial_observation_control import build_conditional_acceleration,decode_humanml263_functional
from itm.models.inertial_sampling_feedback_20261105 import apply_world_displacement,InertialPredictionFeedback
from itm.models.observable_text_feedback_20261106 import ObservableTextFeedback


def fixture():
    n=61;t=np.arange(n)/20;r=np.broadcast_to(np.eye(3),(n,3,3)).copy()
    f=torch.zeros((n,263),dtype=torch.float64);f[:,3]=1.;f[:,46:49]=torch.tensor([0.,1.6,0.])
    d=torch.zeros((n,3),dtype=torch.float64);d[:,1]=torch.from_numpy(.25*np.sin(t*3))
    moving=apply_world_displacement(f,d,mode='translation')
    kwargs=dict(timestamps=t,orientation=r,acceleration=np.zeros((n,3)),lever=[0,.2,0],
        mean=np.zeros(263),std=np.ones(263),device='cpu',tolerance_m_s2=.1)
    return f.T[None,:,None],moving.T[None,:,None],kwargs


def test_text_changes_unobserved_limb_without_head_effect_pass_unchanged():
    still,_,kw=fixture();text=still.clone();text[:,4:7]+=torch.linspace(0,.2,61)[None,None,None,:]
    c=ObservableTextFeedback(mode='m2',**kw);c.reference=(100,still)
    assert c(text,100) is text and not c.trace[-1]['applied']


def test_valid_static_observation_limits_text_induced_motion():
    still,moving,kw=fixture();c=ObservableTextFeedback(mode='m2',**kw);c.reference=(100,still)
    out=c(moving,100);assert c.trace[-1]['applied']
    assert c.trace[-1]['after_RMSE_m_s2']<c.trace[-1]['before_RMSE_m_s2']
    assert c.trace[-1]['displacement_max_m']<=.05000001
    a,b=(decode_humanml263_functional(x[0,:,0].T) for x in (moving,out))
    torch.testing.assert_close(a[:,:,None]-a[:,None,:],b[:,:,None]-b[:,None,:],atol=1e-10,rtol=0)


def test_text_helping_actual_observation_is_kept():
    still,moving,kw=fixture();op=build_conditional_acceleration(kw['timestamps'],kw['orientation'],kw['lever'])
    kw['acceleration']=op.predict(decode_humanml263_functional(moving[0,:,0].T)[:,15].numpy())
    c=ObservableTextFeedback(mode='m2',**kw);c.reference=(100,still)
    assert c(moving,100) is moving and c.trace[-1]['interference_frame_fraction']==0


def test_double_m1_is_exact_existing_two_operation_control():
    _,moving,kw=fixture();expected=InertialPredictionFeedback(mode='translation',**kw)
    y=expected(expected(moving,100),100);c=ObservableTextFeedback(mode='m1_double',**kw)
    torch.testing.assert_close(c(moving,100),y,atol=0,rtol=0);assert len(c.trace)==2


def test_missing_observation_is_exact_identity_without_constructing_operator():
    c=ObservableTextFeedback(mode='m1_m2',enabled=False)
    value=torch.randn(1,263,1,10);assert c(value,0) is value


def test_same_state_reference_is_required():
    still,moving,kw=fixture();c=ObservableTextFeedback(mode='m2',**kw);c.reference=(50,still)
    with pytest.raises(ValueError):c(moving,100)


def test_branch_cache_keeps_original_outputs_and_only_caches_selected_steps():
    still,_,kw=fixture();c=ObservableTextFeedback(mode='m2',**kw)
    class Guide:
        def _run_branches(self,x,t,b):return (x,x+1,x+2,x+3)
    g=Guide();old=c.bind(g);x=torch.zeros_like(still)
    result=g._run_branches(x,torch.tensor([100]),[0]*4)
    assert all(torch.equal(a,b) for a,b in zip(result,old(x,torch.tensor([100]),[0]*4)))
    torch.testing.assert_close(c.reference[1],x+2)
    g._run_branches(x,torch.tensor([99]),[0]*4);assert c.reference[0]==100
