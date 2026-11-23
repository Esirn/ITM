import pytest
import torch
from itm.models.mdm_imu_control import MDMIMUControlConfig, install_imu_control
from itm.models.mdm_last_layer_ablation import restrict_to_last_layer, configure_last_layer_training


def build():
    torch.manual_seed(194)
    model = torch.nn.Module()
    layer = torch.nn.TransformerEncoderLayer(8, 2, 16, dropout=0, batch_first=False)
    original = torch.nn.TransformerEncoder(layer, 8)
    model.seqTransEncoder = original
    config = MDMIMUControlConfig(latent_dim=8, encoder_heads=2, encoder_layers=1, dropout=0,
        encoder_variant='ordered_concat', null_mode='strict', time_encoding='physical_sinusoidal')
    controlled, _, _ = install_imu_control(model, config)
    return model, original, controlled


def test_only_last_residual_is_active_and_inactive_weights_stay_zero():
    model, original, controlled = build()
    parameters = configure_last_layer_training(model)
    assert controlled.injection_layers == (7,)
    expected = sum(p.numel() for p in model.imu_control_encoder.parameters())+8*8
    assert sum(p.numel() for p in parameters) == expected
    with torch.no_grad(): controlled.adapters[7].weight.copy_(.2*torch.eye(8))
    residuals = []
    for observer in controlled.residual_observers:
        observer.register_forward_hook(lambda module, args, out: residuals.append(out.detach().clone()))
    hidden = torch.randn(4, 2, 8); control = torch.randn(4, 2, 8, requires_grad=True)
    assert not controlled.adapters[0](control).requires_grad
    controlled.set_control(control, torch.tensor([True, False]))
    out = controlled(hidden)
    assert all(not torch.count_nonzero(r) for r in residuals[:7])
    assert torch.count_nonzero(residuals[7][:, 0]) and not torch.count_nonzero(residuals[7][:, 1])
    with torch.no_grad(): baseline = original(hidden)
    torch.testing.assert_close(out[:, 1], baseline[:, 1], atol=1e-6, rtol=1e-6)
    assert not torch.allclose(out[:, 0], baseline[:, 0])
    out.square().sum().backward()
    assert controlled.adapters[7].weight.grad is not None and torch.count_nonzero(controlled.adapters[7].weight.grad)
    assert all(a.weight.grad is None and not a.weight.requires_grad for a in controlled.adapters[:7])
    optimizer = torch.optim.AdamW(parameters, lr=.001, weight_decay=.01); optimizer.step()
    assert all(not torch.count_nonzero(a.weight) for a in controlled.adapters[:7])
    assert torch.isfinite(control.grad).all()


def test_missing_nan_control_and_refusal_to_convert_trained_multilayer_weights():
    model, original, controlled = build(); model.eval(); restrict_to_last_layer(model)
    with torch.no_grad():
        controlled.adapters[7].weight.copy_(torch.eye(8))
        hidden = torch.randn(3, 1, 8); baseline = original(hidden)
        controlled.set_control(torch.full_like(hidden, float('nan')), torch.tensor([False]))
        actual = controlled(hidden)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, baseline, atol=1e-6, rtol=1e-6)
    with torch.no_grad(): controlled.adapters[0].weight[0, 0] = .1
    with pytest.raises(ValueError, match='Inactive injection weights'):
        restrict_to_last_layer(model)
