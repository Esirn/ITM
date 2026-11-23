import numpy as np
import torch

from itm.models.inertial_observation_control import decode_humanml263_functional,build_conditional_acceleration
from itm.models.inertial_sampling_feedback_20261105 import (
    apply_world_displacement,representation_metrics,InertialPredictionFeedback,sample_feedback_ddpm,
)
from itm.models.mdm_sampling import sample_addressed_ddpm


def features():
    f=torch.tensor(np.random.RandomState(7).normal(0,.1,(41,263)),dtype=torch.float64)
    f[:,3]+=1.;f[:,0]=.015
    t=torch.arange(41,dtype=torch.float64)/20
    d=torch.stack((.04*torch.sin(t),.03*torch.sin(3*t),.02*torch.sin(2*t)),dim=-1)
    return f,d


def test_translation_preserves_pose_and_existing_velocity_residual():
    f,d=features();p=decode_humanml263_functional(f)
    new=apply_world_displacement(f,d,mode='translation');q=decode_humanml263_functional(new)
    torch.testing.assert_close(q-p,(d-d[:1])[:,None].expand_as(q),atol=1e-12,rtol=0)
    torch.testing.assert_close(q[:,:,None]-q[:,None,:],p[:,:,None]-p[:,None,:],atol=1e-12,rtol=0)
    assert abs(representation_metrics(f)['velocity_channel_residual_RMSE_m_per_frame']-representation_metrics(new)['velocity_channel_residual_RMSE_m_per_frame'])<1e-12
    torch.testing.assert_close(new[:,67:193],f[:,67:193],atol=0,rtol=0)


def test_local_and_translation_have_identical_head_update_but_different_body_effect():
    f,d=features();p=decode_humanml263_functional(f)
    a=decode_humanml263_functional(apply_world_displacement(f,d,mode='head_local'))
    b=decode_humanml263_functional(apply_world_displacement(f,d,mode='translation'))
    torch.testing.assert_close(a[:,15],b[:,15],atol=1e-12,rtol=0)
    torch.testing.assert_close(a[:,:15],p[:,:15],atol=1e-12,rtol=0)
    assert (torch.linalg.vector_norm(a[:,15]-a[:,12],dim=-1)-torch.linalg.vector_norm(p[:,15]-p[:,12],dim=-1)).abs().max()>.001


def test_feedback_uses_supplied_measurement_with_bounded_real_feature_update():
    f,d=features();n=len(f);t=np.arange(n)/20;r=np.broadcast_to(np.eye(3),(n,3,3)).copy();op=build_conditional_acceleration(t,r,[0,.2,0])
    p=decode_humanml263_functional(f).numpy();observed=op.predict(p[:,15]+np.sin(t[:,None]*3)*.3)
    controller=InertialPredictionFeedback(timestamps=t,orientation=r,acceleration=observed,lever=[0,.2,0],mean=np.zeros(263),std=np.ones(263),mode='translation',device='cpu')
    x=f.T[None,:,None].float();out=controller(x,100)
    assert controller.trace[0]['after_RMSE_m_s2']<controller.trace[0]['before_RMSE_m_s2']
    assert controller.trace[0]['displacement_max_m']<=.05000001
    assert torch.isfinite(out).all()


def test_zero_strength_is_exact_identity():
    f,_=features();n=len(f)
    controller=InertialPredictionFeedback(timestamps=np.arange(n)/20,orientation=np.broadcast_to(np.eye(3),(n,3,3)),acceleration=np.zeros((n,3)),lever=[0,.2,0],mean=np.zeros(263),std=np.ones(263),mode='translation',device='cpu',strength=0)
    x=f.T[None,:,None].float();assert controller(x,0) is x and not controller.trace[0]['applied']


class Model(torch.nn.Module):
    njoints=263
    nfeats=1


class Diffusion:
    num_timesteps=5
    def p_mean_variance(self,model,x,t,**kwargs):
        clean=.7*x.double()+.1
        mean,*_=self.q_posterior_mean_variance(x_start=clean,x_t=x,t=t)
        return dict(mean=mean,pred_xstart=clean,log_variance=torch.zeros_like(x)-3.)
    def q_posterior_mean_variance(self,*,x_start,x_t,t):
        return .8*x_start+.2*x_t,None,None


def test_new_sampler_disabled_and_identity_callback_replay_original_noise_and_output():
    m=Model().eval();kw=dict(y={},lengths=torch.tensor([11]),case_ids=['fixed-feedback-test'],sample_seed=20261112,backbone_id='a'*64)
    expected,old=sample_addressed_ddpm(m,Diffusion(),**kw)
    for callback in (None,lambda x,t:x):
        actual,plan=sample_feedback_ddpm(m,Diffusion(),feedback=callback,feedback_steps=(4,2,0),**kw)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        assert plan[0]['random_plan_id']==old[0]['random_plan_id']


def test_feedback_changes_subsequent_denoising_state_not_only_final_coordinates():
    m=Model().eval();kw=dict(y={},lengths=torch.tensor([11]),case_ids=['fixed-feedback-test'],sample_seed=20261112,backbone_id='a'*64)
    base,_=sample_feedback_ddpm(m,Diffusion(),feedback_steps=(),**kw)
    actual,_=sample_feedback_ddpm(m,Diffusion(),feedback=lambda x,t:x+.5,feedback_steps=(4,),**kw)
    torch.testing.assert_close(actual-base,torch.full_like(base,.4*.76**4),atol=1e-12,rtol=0)
