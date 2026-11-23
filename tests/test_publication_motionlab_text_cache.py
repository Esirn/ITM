"""The NPZ cache must not decompress its full arrays once per source."""
from collections import Counter
import numpy as np
import pytest
from publication_motionlab_text_cache import load_text_cache


def test_compressed_arrays_are_loaded_once_with_exact_source_slices(monkeypatch):
    ids = ['000001', '000002', '000003']
    values = dict(ids=np.array(ids), pooled=np.arange(3 * 768, dtype=np.float32).reshape(3, 1, 768),
                  hidden=np.arange(3 * 77 * 768, dtype=np.float32).reshape(3, 77, 768),
                  empty_pooled=np.zeros((1, 1, 768), np.float32), empty_hidden=np.zeros((1, 77, 768), np.float32))
    reads = Counter()

    class Archive:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def __getitem__(self, key):
            reads[key] += 1
            return values[key]

    monkeypatch.setattr(np, 'load', lambda path: Archive())
    cache, empty = load_text_cache('unused.npz', ids)
    assert reads == Counter({key: 1 for key in values})
    for i, mid in enumerate(ids):
        np.testing.assert_array_equal(cache[mid][0], values['pooled'][i:i + 1])
        np.testing.assert_array_equal(cache[mid][1], values['hidden'][i:i + 1])
    np.testing.assert_array_equal(empty[0], values['empty_pooled'])
    np.testing.assert_array_equal(empty[1], values['empty_hidden'])
    with pytest.raises(ValueError, match='source identity'):
        load_text_cache('unused.npz', ids[::-1])
