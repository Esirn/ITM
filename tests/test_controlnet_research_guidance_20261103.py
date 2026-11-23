import torch
from controlnet_research_guidance_20261103 import current,conditional_text

def values():
    g=torch.Generator().manual_seed(20261103)
    return [torch.randn((2,263,1,16),generator=g,dtype=torch.float64) for _ in range(4)]

def test_current_imu_only_prediction_cancels_at_unit_scales():
    u,t,i,ti=values()
    torch.testing.assert_close(current(u,t,i,ti),ti+1.5*(t-u),atol=1e-12,rtol=0)
    torch.testing.assert_close(current(u,t,i*100,ti),current(u,t,i,ti),atol=1e-12,rtol=0)

def test_conditional_text_uses_the_text_effect_with_imu_present():
    u,t,i,ti=values()
    torch.testing.assert_close(conditional_text(u,t,i,ti),i+2.5*(ti-i),atol=1e-12,rtol=0)

def test_both_return_the_same_native_text_cfg_when_imu_missing():
    u,t,_,_=values();expected=u+2.5*(t-u)
    for fn in [current,conditional_text]:torch.testing.assert_close(fn(u,t,u,t),expected,atol=1e-12,rtol=0)
