import copy
import torch
from itm.models.mdm_imu_control import MDMIMUControlConfig, make_imu_control_encoder
from itm.models.imu_framewise_ablation import install_framewise_attention


def encoders():
    torch.manual_seed(871)
    config = MDMIMUControlConfig(latent_dim=16, encoder_heads=2, encoder_layers=2, dropout=0,
        encoder_variant='ordered_concat', null_mode='strict', time_encoding='physical_sinusoidal')
    temporal = make_imu_control_encoder(config).eval()
    framewise = copy.deepcopy(temporal)
    install_framewise_attention(framewise)
    return temporal, framewise


def test_other_frames_have_no_influence_but_current_frame_still_controls():
    temporal, framewise = encoders()
    values = torch.randn(1, 4, 6, 12, requires_grad=True)
    sensors = torch.tensor([[False, False, False, False, True, False]])
    present = torch.tensor([True])
    a = framewise(values, sensors, condition_present=present)
    changed = values.detach().clone(); changed[:, 2, 4] += 5
    b = framewise(changed, sensors, condition_present=present)
    torch.testing.assert_close(a[:, [0, 1, 3]], b[:, [0, 1, 3]], atol=0, rtol=0)
    assert not torch.allclose(a[:, 2], b[:, 2])
    assert not torch.allclose(temporal(values, sensors, condition_present=present)[:, 0],
                              temporal(changed, sensors, condition_present=present)[:, 0])
    a[:, 0].square().sum().backward()
    assert torch.count_nonzero(values.grad[:, 0, 4])
    assert not torch.count_nonzero(values.grad[:, 1:])
    assert temporal.state_dict().keys() == framewise.state_dict().keys()
    assert all(torch.equal(v, framewise.state_dict()[k]) for k, v in temporal.state_dict().items())


def test_padding_missing_and_valid_static_observations_keep_original_contract():
    _, model = encoders()
    values = torch.zeros(2, 4, 6, 12); values[:, :, 4, 3:] = torch.eye(3).reshape(-1)
    sensors = torch.tensor([[False, False, False, False, True, False]]).expand(2, -1)
    valid = torch.tensor([[True, True, False, False], [False, False, False, False]])
    values[~valid] = float('nan'); values.requires_grad_()
    out = model(values, sensors, valid, condition_present=torch.tensor([True, True]))
    assert torch.isfinite(out).all() and torch.count_nonzero(out[0, :2])
    assert not torch.count_nonzero(out[~valid])
    out.square().sum().backward()
    assert torch.isfinite(values.grad).all()
    missing = model(values.detach(), sensors, valid, condition_present=torch.tensor([False, False]))
    assert not torch.count_nonzero(missing)
