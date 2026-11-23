import torch
from itm.models.mdm_imu_control import MDMIMUControlConfig
from itm.models.mdm_controlnet_baseline import install_controlnet_imu,configure_controlnet_training
from itm.models.mdm_frozen_copy import configure_frozen_copy_training


class ToyMDM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seqTransEncoder=torch.nn.TransformerEncoder(
            torch.nn.TransformerEncoderLayer(8,2,16,dropout=.1),2,enable_nested_tensor=False)
    def forward(self,x,t=None,y=None):return self.seqTransEncoder(x)


def setup():
    torch.manual_seed(23);model=ToyMDM()
    config=MDMIMUControlConfig(latent_dim=8,encoder_heads=2,encoder_layers=1,dropout=.1,
        encoder_variant='ordered_concat',null_mode='strict',time_encoding='physical_sinusoidal')
    control,encoder,handles=install_controlnet_imu(model,config)
    return model,control,encoder


def test_only_copied_parameter_trainability_changes_and_dropout_is_retained():
    full,a,_=setup();frozen,b,_=setup()
    original=configure_controlnet_training(full)
    parameters=configure_frozen_copy_training(frozen)
    for (k,x),(j,y) in zip(full.named_parameters(),frozen.named_parameters()):
        assert k==j and torch.equal(x,y)
        assert y.requires_grad==(x.requires_grad and not k.startswith('seqTransEncoder.control_layers.'))
    assert sum(p.numel() for p in full.parameters() if p.requires_grad)-sum(p.numel() for p in parameters)==sum(p.numel() for p in b.control_layers.parameters())
    assert a.control_layers.training and b.control_layers.training and not b.layers.training
    assert [m.p for m in a.control_layers.modules() if isinstance(m,torch.nn.Dropout)]==[m.p for m in b.control_layers.modules() if isinstance(m,torch.nn.Dropout)]


def test_same_cached_inputs_and_dropout_address_give_identical_preupdate_outputs():
    full,a,_=setup();frozen,b,_=setup();configure_controlnet_training(full);configure_frozen_copy_training(frozen)
    for ac,bc in zip([a.input_projection,*a.adapters],[b.input_projection,*b.adapters]):
        torch.nn.init.normal_(ac.weight,std=.03);bc.weight.data.copy_(ac.weight)
    x=torch.randn(6,2,8);y=dict(imu_control=torch.randn(2,5,8),imu_condition_present=torch.ones(2,dtype=torch.bool))
    torch.manual_seed(71);left=full(x,y=y)
    torch.manual_seed(71);right=frozen(x,y=y)
    assert torch.equal(left,right)


def test_gradients_cross_frozen_copy_into_encoder_without_changing_copy_weights():
    model,control,encoder=setup();parameters=configure_frozen_copy_training(model)
    for connector in [control.input_projection,*control.adapters]:torch.nn.init.normal_(connector.weight,std=.03)
    original={k:v.clone() for k,v in control.control_layers.state_dict().items()}
    y=dict(imu=torch.randn(2,5,6,12),sensor_mask=torch.tensor([[False]*4+[True,False]]*2),
        imu_condition_present=torch.ones(2,dtype=torch.bool),imu_frame_mask=torch.ones(2,5,dtype=torch.bool),imu_timestamps=torch.arange(5)[None].expand(2,-1)/20)
    optimizer=torch.optim.AdamW(parameters,lr=.01,weight_decay=.01)
    prediction=model(torch.randn(6,2,8),y=y);prediction.square().mean().backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in encoder.parameters())
    assert torch.count_nonzero(control.input_projection.weight.grad)
    assert all(p.grad is None for p in control.control_layers.parameters())
    assert all(p.grad is None for p in control.layers.parameters())
    optimizer.step()
    assert all(torch.equal(v,original[k]) for k,v in control.control_layers.state_dict().items())


def test_missing_gate_remains_exact_after_nonzero_connectors():
    model,control,_=setup();configure_frozen_copy_training(model);model.eval()
    for connector in [control.input_projection,*control.adapters]:torch.nn.init.normal_(connector.weight,std=.03)
    x=torch.randn(6,2,8);reference=model(x,y={})
    y=dict(imu_control=torch.full((2,5,8),float('nan')),imu_condition_present=torch.zeros(2,dtype=torch.bool))
    assert torch.equal(model(x,y=y),reference)
