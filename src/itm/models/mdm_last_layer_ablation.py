"""Absolute IMU control only after the final MDM Transformer layer."""
from itm.models.torch_frame_baseline import require_torch


def _zero_adapter(adapter):
    torch = require_torch()

    class FrozenZeroAdapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Keep the original checkpoint keys and zero tensors, without an
            # unnecessary E(I) -> zero projection -> denoiser gradient path.
            self.weight = adapter.weight
            self.bias = adapter.bias
            self._zero_injection = True

        def forward(self, values):
            return torch.zeros_like(values)

    return FrozenZeroAdapter()


def restrict_to_last_layer(model):
    torch = require_torch()
    controlled = model.seqTransEncoder
    if len(controlled.adapters) != len(controlled.layers):
        raise ValueError('One additive adapter per MDM layer is required')
    last = len(controlled.layers)-1
    for index, adapter in enumerate(controlled.adapters):
        if adapter.bias is None or torch.count_nonzero(adapter.bias).item():
            raise ValueError('All adapter biases must remain zero')
        adapter.bias.requires_grad_(False)
        if index != last:
            if torch.count_nonzero(adapter.weight).item():
                raise ValueError('Inactive injection weights must be zero; no trained multi-layer conversion')
            adapter.weight.requires_grad_(False)
            if not getattr(adapter, '_zero_injection', False):
                controlled.adapters[index] = _zero_adapter(adapter)
    controlled.injection_layers = (last,)
    return last


def configure_last_layer_training(model):
    from itm.models.mdm_imu_control import configure_control_training
    configure_control_training(model)
    restrict_to_last_layer(model)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def load_last_layer_model(package, state, device):
    from run_mdm_correction_worker import load_model
    if state.get('checkpoint_schema') == 'publication-last-layer-imu-v1':
        if state.get('injection_layers') != [7] or not state.get('inactive_adapter_weights_frozen_zero'):
            raise ValueError('Explicit final-layer injection identity is required')
    elif state.get('checkpoint_schema'):
        raise ValueError('Cannot reinterpret another trained architecture as final-layer injection')
    values = load_model(package, state, device)
    if restrict_to_last_layer(values[0]) != 7:
        raise ValueError('This experiment requires the original eight-layer MDM')
    return values
