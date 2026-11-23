from dataclasses import replace
from copy import deepcopy
import pytest
import torch

from itm.models.mdm_imu_control import MDMIMUControlConfig
from itm.models.mdm_controlnet_baseline import install_controlnet_imu, configure_controlnet_training


class ToyMDM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seqTransEncoder = torch.nn.TransformerEncoder(
            torch.nn.TransformerEncoderLayer(8, 2, 16, dropout=0.), 2, enable_nested_tensor=False)

    def forward(self, src, timesteps=None, y=None):
        return self.seqTransEncoder(src)


def setup():
    torch.manual_seed(17)
    model = ToyMDM().eval()
    original = deepcopy(model.seqTransEncoder).eval()
    config = MDMIMUControlConfig(latent_dim=8, encoder_heads=2, encoder_layers=1,
        dropout=0., null_mode='strict', encoder_variant='ordered_concat', time_encoding='physical_sinusoidal')
    control, encoder, handles = install_controlnet_imu(model, config)
    return model, original, control, encoder, handles


def condition(frames=5):
    return dict(imu_control=torch.randn(2, frames, 8), imu_condition_present=torch.tensor([True, True]),
                imu_frame_mask=torch.ones(2, frames, dtype=torch.bool))


def test_zero_initialization_is_exact_pretrained_and_independent_copy():
    model, original, control, _, _ = setup()
    model.eval()
    src = torch.randn(6, 2, 8)
    assert torch.equal(model(src, y=condition()), original(src))
    for old, new in zip(control.layers.parameters(), control.control_layers.parameters()):
        assert torch.equal(old, new)
        assert old.data_ptr() != new.data_ptr()
    model(src, y={})
    assert control.control is None


def test_missing_gate_stays_exact_after_nonzero_connections_and_nan_cache():
    model, original, control, _, _ = setup()
    model.eval()
    for c in [control.input_projection, *control.adapters]:
        torch.nn.init.normal_(c.weight, std=.1)
    src = torch.randn(6, 2, 8)
    y = condition()
    y['imu_condition_present'][:] = False
    y['imu_control'][:] = float('nan')
    assert torch.equal(model(src, y=y), original(src))
    y = condition()
    assert not torch.equal(model(src, y=y), original(src))


def test_gradients_train_branch_and_encoder_but_never_pretrained_weights():
    model, _, control, encoder, _ = setup()
    configure_controlnet_training(model)
    assert not control.layers.training
    assert control.control_layers.training and encoder.training
    src = torch.randn(6, 2, 8)
    model(src, y=condition()).square().mean().backward()
    assert any(torch.count_nonzero(c.weight.grad) for c in control.adapters)
    assert all(p.grad is None for p in control.layers.parameters())
    for c in [control.input_projection, *control.adapters]:
        torch.nn.init.normal_(c.weight, std=.1)
        assert c.bias.requires_grad is False
    model.zero_grad(set_to_none=True)
    y = dict(imu=torch.randn(2, 5, 6, 12), sensor_mask=torch.tensor([[False]*4+[True,False]]*2),
             imu_frame_mask=torch.ones(2,5,dtype=torch.bool),imu_condition_present=torch.tensor([True,True]),
             imu_timestamps=torch.arange(5)[None].expand(2,-1)/20)
    model(src, y=y).square().mean().backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in encoder.parameters())
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in control.control_layers.parameters())
    assert all(p.grad is None for p in control.layers.parameters())


def test_bad_lengths_rejected_cache_cleared_and_delta_not_silently_accepted():
    model, _, control, _, _ = setup()
    with pytest.raises(ValueError, match='shape'):
        model(torch.randn(8, 2, 8), y=condition())
    assert control.control is None
    config = MDMIMUControlConfig(null_mode='strict', reference_mode='static_delta')
    with pytest.raises(ValueError, match='absolute'):
        install_controlnet_imu(ToyMDM(), config)
