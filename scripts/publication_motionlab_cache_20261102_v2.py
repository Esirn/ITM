"""Restore the historical native XPos state without a data-dependent warmup."""
import torch

def initialize_native_cache(model, max_frames=196):
    assert max_frames == 196
    rows=[]
    with torch.no_grad():
        for name,module in model.denoiser.named_modules():
            if type(module).__name__ != 'RotaryEmbedding':continue
            assert module.use_xpos and module.cache_if_possible
            assert int(module.cached_scales_seq_len)<=max_frames
            assert int(module.cached_freqs_seq_len)<=max_frames
            seq=module.get_seq_pos(max_frames,device=next(model.parameters()).device,dtype=torch.float32)
            module.forward(seq,seq_len=max_frames);module.get_scale(seq,seq_len=max_frames)
            assert int(module.cached_scales_seq_len)==max_frames
            assert int(module.cached_freqs_seq_len)==max_frames
            rows.append(dict(name=name,cached_scales_seq_len=max_frames,cached_freqs_seq_len=max_frames))
    assert len(rows)==9, len(rows)
    return dict(status='initialized',max_frames=max_frames,modules=rows,
                source='Historical train/val maximum196 before preview sampling; no motion or IMU required')
