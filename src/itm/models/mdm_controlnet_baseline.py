"""ControlNet-style MDM adaptation for sparse IMU, not the official image model.

The pretrained encoder is frozen. An independent, pretrained copy processes
the noisy motion/text/time tokens plus a zero-projected absolute IMU encoding.
Eight zero projections inject its successive states into the original layers.
"""
from copy import deepcopy

from itm.models.mdm_imu_control import make_imu_control_encoder, set_mdm_imu_control
from itm.models.torch_frame_baseline import require_torch


def install_controlnet_imu(model, config):
    torch = require_torch()
    original = model.seqTransEncoder
    if not isinstance(original, torch.nn.TransformerEncoder):
        raise TypeError('A pretrained TransformerEncoder is required')
    if (config.reference_mode, config.null_mode, config.adapter_variant) != ('none', 'strict', 'additive'):
        raise ValueError('This baseline requires absolute encoding and strict additive gates')

    class ControlNetEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers, self.norm = original.layers, original.norm
            self.control_layers = deepcopy(original.layers)
            self.input_projection = torch.nn.Linear(config.latent_dim, config.latent_dim)
            self.adapters = torch.nn.ModuleList([
                torch.nn.Linear(config.latent_dim, config.latent_dim) for _ in self.layers
            ])
            for connector in [self.input_projection, *self.adapters]:
                torch.nn.init.zeros_(connector.weight)
                torch.nn.init.zeros_(connector.bias)
                connector.bias.requires_grad_(False)
            self.null_mode, self.reference_mode = 'strict', 'none'
            self.set_control(None)

        def set_control(self, control, presence=None, frame_mask=None):
            self.control, self.presence, self.frame_mask = control, presence, frame_mask

        def forward(self, src, mask=None, src_key_padding_mask=None, **kwargs):
            control, present, valid = self.control, self.presence, self.frame_mask
            self.set_control(None)
            output, branch, gate = src, None, None
            if control is not None:
                gate = torch.ones_like(control[..., :1], dtype=torch.bool)
                if present is not None:
                    gate = gate & present[None, :, None]
                if valid is not None:
                    if valid.shape != (control.shape[1], control.shape[0]):
                        raise ValueError('Cached control and frame mask lengths differ')
                    gate = gate & valid.transpose(0, 1)[..., None]
                if control.shape[0] == src.shape[0] - 1:
                    control = torch.cat((torch.zeros_like(control[:1]), control))
                    gate = torch.cat((torch.zeros_like(gate[:1]), gate))
                if control.shape != src.shape:
                    raise ValueError('Control shape does not match MDM sequence')
                # Missing observations, including nonfinite unused values, are
                # excluded before the input projection and at every injection.
                clean = torch.where(gate, control, 0)
                branch = src + torch.where(gate, self.input_projection(clean), 0)
            for index, layer in enumerate(self.layers):
                output = layer(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask, **kwargs)
                if branch is not None:
                    branch = self.control_layers[index](branch, src_mask=mask,
                                                       src_key_padding_mask=src_key_padding_mask, **kwargs)
                    output = output + torch.where(gate, self.adapters[index](branch), 0)
            return self.norm(output) if self.norm is not None else output

    controlled = ControlNetEncoder()
    encoder = make_imu_control_encoder(config)
    model.seqTransEncoder, model.imu_control_encoder = controlled, encoder

    def prepare(module, args, kwargs):
        y = kwargs.get('y', args[2] if len(args) >= 3 else None) or {}
        if y.get('_raw_backbone_bypass', False):
            controlled.set_control(None)
        else:
            set_mdm_imu_control(controlled, encoder, y)

    def clear(module, args, output):
        controlled.set_control(None)

    pre = model.register_forward_pre_hook(prepare, with_kwargs=True)
    post = model.register_forward_hook(clear, always_call=True)

    class Handles:
        def remove(self):
            pre.remove()
            post.remove()
            controlled.set_control(None)

    return controlled, encoder, Handles()


def configure_controlnet_training(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    control = model.seqTransEncoder
    for module in (model.imu_control_encoder, control.control_layers, control.input_projection, control.adapters):
        module.train()
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    for connector in [control.input_projection, *control.adapters]:
        connector.bias.requires_grad_(False)
    return [p for p in model.parameters() if p.requires_grad]


def convert_loaded_model(values, state):
    """Reuse the audited MDM loader, replacing only its control implementation."""
    from itm.models.mdm_imu_control import MDMIMUControlConfig
    model, diffusion, _, _, original, old_handles, backbone = values
    old_handles.remove()
    model.seqTransEncoder = original
    controlled, encoder, handles = install_controlnet_imu(model, MDMIMUControlConfig(**state['control_config']))
    encoder.load_state_dict(state['imu_encoder'])
    if 'control_layers' in state:
        controlled.control_layers.load_state_dict(state['control_layers'])
        controlled.input_projection.load_state_dict(state['input_projection'])
        controlled.adapters.load_state_dict(state['adapters'])
    device = next(original.parameters()).device
    model.to(device)
    model.eval()
    original.eval()
    return model, diffusion, controlled, encoder, original, handles, backbone
