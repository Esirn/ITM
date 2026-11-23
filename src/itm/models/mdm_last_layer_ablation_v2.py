"""Same final-layer model; explicit guarded HumanML-only runtime adaptation."""
from itm.models.mdm_last_layer_ablation import restrict_to_last_layer, configure_last_layer_training


def load_last_layer_model(package, state, device):
    from mdm_ric_only_runtime import load_ric_model
    if state.get('checkpoint_schema') == 'publication-last-layer-imu-v1':
        if state.get('injection_layers') != [7] or not state.get('inactive_adapter_weights_frozen_zero'):
            raise ValueError('Explicit final-layer injection identity is required')
    elif state.get('checkpoint_schema'):
        raise ValueError('Cannot reinterpret another trained architecture as final-layer injection')
    values = load_ric_model(package, state, device)
    if restrict_to_last_layer(values[0]) != 7:
        raise ValueError('This experiment requires the original eight-layer MDM')
    return values
