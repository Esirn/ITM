"""Parameter-preserving ablation of cross-frame attention in the IMU encoder."""
from itm.models.torch_frame_baseline import require_torch


def install_framewise_attention(encoder):
    """Restrict valid queries to their own frame; keep all weights and time codes."""
    torch = require_torch()
    if getattr(encoder, 'temporal_connectivity', 'full') != 'full':
        raise ValueError('Framewise attention is already installed')
    heads = encoder.config.encoder_heads

    def restrict(module, args, kwargs):
        hidden = args[0] if args else kwargs['src']
        if kwargs.get('mask') is not None or len(args) > 1:
            raise ValueError('The framewise IMU ablation owns the attention mask')
        batch, frames, _ = hidden.shape
        blocked = (~torch.eye(frames, device=hidden.device, dtype=torch.bool))[None].expand(batch, -1, -1).clone()
        padding = kwargs.get('src_key_padding_mask')
        if padding is not None:
            if padding.dtype != torch.bool:
                raise ValueError('Expected the encoder boolean padding mask')
            # Invalid query rows are discarded by the original encoder. Give
            # them one safe key to avoid undefined all-masked attention/gradients.
            first = (~padding).to(torch.int64).argmax(-1)
            invalid = padding.nonzero(as_tuple=False)
            blocked[invalid[:, 0], invalid[:, 1], first[invalid[:, 0]]] = False
        kwargs = dict(kwargs, mask=blocked.repeat_interleave(heads, 0))
        return args, kwargs

    handle = encoder.temporal_encoder.register_forward_pre_hook(restrict, with_kwargs=True)
    encoder.temporal_connectivity = 'diagonal'
    return handle


def load_framewise_model(package, state, device):
    from run_mdm_correction_worker import load_model
    if state.get('checkpoint_schema') == 'publication-framewise-imu-v1':
        if state.get('temporal_connectivity') != 'diagonal':
            raise ValueError('Framewise checkpoint needs explicit diagonal connectivity')
    elif state.get('checkpoint_schema'):
        raise ValueError('Cannot reinterpret a trained checkpoint as framewise')
    values = load_model(package, state, device)
    install_framewise_attention(values[3])
    return values
