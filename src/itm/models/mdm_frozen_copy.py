"""One-factor ControlNet ablation: freeze copied layers, retain their dropout."""
from itm.models.mdm_controlnet_baseline import configure_controlnet_training


def configure_frozen_copy_training(model):
    configure_controlnet_training(model)
    # Keep train-mode dropout identical to the fully trainable-copy comparator.
    # Do not use no_grad: encoder/input-connector gradients cross these layers.
    for parameter in model.seqTransEncoder.control_layers.parameters():
        parameter.requires_grad_(False)
    return [p for p in model.parameters() if p.requires_grad]
