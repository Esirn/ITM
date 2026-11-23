import numpy as np
import pytest

from itm.metrics.humanml_semantics import (
    all_pair_diversity, evaluator_features, padded_motion,
    restore_embedding_order, retrieval_rows, text_tokens,
)


def test_normalization_roundtrip_and_padding_stays_evaluator_zero():
    raw = np.arange(40 * 263, dtype=np.float32).reshape(40, 263) / 1000
    source_mean, source_std = np.full(263, 3.), np.full(263, 2.)
    eval_mean, eval_std = np.full(263, -1.), np.full(263, 4.)
    normalized = (raw - source_mean) / source_std
    converted = evaluator_features(normalized, source_mean, source_std, eval_mean, eval_std)
    np.testing.assert_allclose(converted * eval_std + eval_mean, raw, atol=1e-6)
    padded = padded_motion(converted, 40)
    np.testing.assert_array_equal(padded[:40], converted)
    assert not padded[40:].any()
    with pytest.raises(ValueError, match="positive"):
        evaluator_features(normalized, source_mean, np.zeros(263), eval_mean, eval_std)
    with pytest.raises(ValueError, match="Complete"):
        padded_motion(converted, 39)


def test_two_independent_sorts_restore_original_ids_even_with_ties():
    caption_lengths = np.array([7, 22, 7, 12])
    frame_lengths = np.array([163, 40, 163, 120])
    caption_order = np.argsort(caption_lengths)[::-1]
    motion_order = np.argsort(frame_lengths[caption_order])[::-1]
    ids = np.arange(4)[:, None]
    sorted_embeddings = ids[caption_order][motion_order]
    np.testing.assert_array_equal(restore_embedding_order(
        sorted_embeddings, caption_order, motion_order), ids)
    with pytest.raises(ValueError, match="permutations"):
        restore_embedding_order(sorted_embeddings, [0, 0, 2, 3], motion_order)


def test_selected_tokens_truncate_text_only_not_motion_or_caption_identity():
    tokens, length, original = text_tokens(" ".join(f"word{i}/NOUN" for i in range(24)))
    assert length == 22 and original == 24 and len(tokens) == 22
    assert tokens[0] == "sos/OTHER" and tokens[-1] == "eos/OTHER"
    short, length, original = text_tokens("walk/VERB")
    assert length == 3 and original == 1 and short[3:] == ["unk/OTHER"] * 19
    with pytest.raises(ValueError, match="word/POS"):
        text_tokens("")


def test_retrieval_detects_identity_swap_and_diversity_is_deterministic():
    text = np.eye(32)
    scores, ranks, distances = retrieval_rows(text, text)
    assert not scores.any() and np.all(ranks == 1) and distances.shape == (32, 32)
    swapped = text.copy(); swapped[[0, 1]] = swapped[[1, 0]]
    scores, ranks, _ = retrieval_rows(text, swapped)
    assert np.all(ranks[:2] > 1) and np.all(scores[:2] > 0)
    assert all_pair_diversity(text) == pytest.approx(np.sqrt(2))
    assert all_pair_diversity(np.zeros((32, 2))) == 0
