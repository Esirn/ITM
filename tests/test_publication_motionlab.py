import numpy as np
import torch
from itm.models.publication_motionlab import velocity,make_adapter,flow_timestep,convert_features
from itm.models.mdm_imu_control import MDMIMUControlConfig


def test_missing_control_uses_native_text_instructions_without_hint_even_for_nan():
    class Model:
        instructions={name:torch.tensor([[float(i)]]) for i,name in enumerate(['uncond','text','hint','text_hint'])}
        def denoiser(self,**kwargs):
            self.kwargs=kwargs;return (kwargs['hidden_states']+kwargs['instructions'][:,:,None],)
    model=Model();x=torch.zeros(1,5,263);text=(torch.ones(1,77,2),);empty=(torch.zeros(1,77,2),)
    output=velocity(model,x,torch.tensor(400),text,empty,torch.full((1,5,512),float('nan')),present=False)
    assert torch.isfinite(output).all() and torch.equal(output,torch.full_like(output,5.75))
    assert 'hint' not in model.kwargs and model.kwargs['text_lengths']==[0,77]
    assert model.kwargs['instructions'].flatten().tolist()==[0.,1.]


def test_valid_zero_observation_remains_present_and_missing_nonfinite_is_gated():
    config=MDMIMUControlConfig(latent_dim=8,encoder_heads=2,encoder_layers=1,dropout=0,imu_drop_probability=0,
        encoder_variant='ordered_concat',null_mode='strict',time_encoding='physical_sinusoidal')
    adapter=make_adapter(config).eval();x=torch.zeros(1,5,6,12);s=torch.tensor([[False]*4+[True,False]])
    valid=torch.ones(1,5,dtype=torch.bool);times=torch.arange(5)[None]/20
    tokens,present=adapter(x,s,valid,times,torch.tensor([True]));assert present.item()
    tokens,present=adapter(torch.full_like(x,float('nan')),s,valid,times,torch.tensor([False]))
    assert not present.item() and torch.equal(tokens,torch.zeros_like(tokens))


def test_native_normalization_roundtrip_and_flow_time_is_independent_of_mdm_time():
    x=np.arange(263,dtype=np.float32)[None];a=np.linspace(-1,1,263,dtype=np.float32);b=np.linspace(1,2,263,dtype=np.float32)
    y=convert_features(x,a,b,a*2,b*3);z=convert_features(y,a*2,b*3,a,b)
    np.testing.assert_allclose(z,x,rtol=2e-7,atol=2e-5)
    times=[flow_timestep(12,i) for i in range(12000)]
    assert min(times)==0 and max(times)==1000 and times==[flow_timestep(12,i) for i in range(12000)]
