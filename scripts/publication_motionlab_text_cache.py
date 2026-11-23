"""Read compressed native CLIP arrays once, then slice individual sources."""
import numpy as np


def load_text_cache(path, expected_ids):
    keys = ('ids', 'pooled', 'hidden', 'empty_pooled', 'empty_hidden')
    with np.load(path) as archive:
        arrays = {key: archive[key] for key in keys}
    ids = arrays['ids'].tolist()
    if ids != list(expected_ids):
        raise ValueError('Native text cache source identity mismatch')
    if arrays['pooled'].shape != (len(ids), 1, 768) or arrays['hidden'].shape != (len(ids), 77, 768):
        raise ValueError('Native text cache feature shape mismatch')
    if arrays['empty_pooled'].shape != (1, 1, 768) or arrays['empty_hidden'].shape != (1, 77, 768):
        raise ValueError('Native empty text cache shape mismatch')
    cache = {
        mid: (arrays['pooled'][i:i + 1].copy(), arrays['hidden'][i:i + 1].copy())
        for i, mid in enumerate(ids)
    }
    return cache, tuple(arrays[key].copy() for key in ('empty_pooled', 'empty_hidden'))
