import torch
from itm.models.publication_direct_baselines import paired_models,sequence_mse


def inputs(length=5):
    return [torch.randn(1,length,6,12),torch.tensor([[False,False,False,False,True,False]]),
        torch.ones(1,length,dtype=torch.bool),torch.arange(length)[None]/20,torch.randn(1,512)]


def test_missing_slots_and_padding_cannot_leak_into_valid_predictions():
    model=paired_models(12)['simple_text_imu'].eval();x=inputs();a=model(*x)
    x[0][:,:,:4]=float('nan');x[0][:,:,5]=float('nan')
    torch.testing.assert_close(model(*x),a,atol=0,rtol=0)
    x[0]=torch.cat((x[0],torch.full((1,3,6,12),float('nan'))),1)
    x[2]=torch.cat((x[2],torch.zeros(1,3,dtype=torch.bool)),1)
    x[3]=torch.cat((x[3],torch.full((1,3),float('nan'))),1)
    b=model(*x);torch.testing.assert_close(b[:,:5],a,atol=1e-6,rtol=1e-6)
    assert torch.count_nonzero(b[:,5:])==0


def test_paired_weights_and_imu_only_ignores_text_but_text_model_responds():
    models=paired_models(17)
    for k,v in models['simple_imu_only'].state_dict().items():assert torch.equal(v,models['simple_text_imu'].state_dict()[k])
    x=inputs()
    for arm,m in models.items():
        m.eval();a=m(*x);x[4]=x[4]+1;b=m(*x)
        assert torch.equal(a,b)==(arm=='simple_imu_only')


def test_loss_gives_equal_clip_weight_instead_of_equal_frame_weight():
    target=torch.zeros(2,4,1);prediction=torch.tensor([[[1.],[99.],[99.],[99.]],[[3.],[3.],[3.],[3.]]])
    mask=torch.tensor([[True,False,False,False],[True,True,True,True]])
    assert sequence_mse(prediction,target,mask)==5
