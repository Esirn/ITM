"""Identity-preserving preparation and diagnostics for full-clip HumanML evaluation."""
from __future__ import annotations

import numpy as np


def evaluator_features(normalized, source_mean, source_std, evaluator_mean, evaluator_std):
    arrays = [np.asarray(x, dtype=np.float32) for x in
              (normalized, source_mean, source_std, evaluator_mean, evaluator_std)]
    motion, mean, std, eval_mean, eval_std = arrays
    if motion.ndim != 2 or motion.shape[1] != 263:
        raise ValueError("Complete (T,263) features required")
    if any(x.shape != (263,) for x in arrays[1:]) or any(not np.isfinite(x).all() for x in arrays):
        raise ValueError("Finite 263-dimensional normalization required")
    if np.any(std <= 0) or np.any(eval_std <= 0):
        raise ValueError("Strictly positive scales required")
    return ((motion * std + mean - eval_mean) / eval_std).astype(np.float32)


def padded_motion(motion, frames, maximum=196):
    motion = np.asarray(motion, dtype=np.float32)
    if motion.shape != (frames, 263) or not 40 <= frames <= maximum or not np.isfinite(motion).all():
        raise ValueError("Complete finite clip required; no cropping or stretching")
    result = np.zeros((maximum, 263), dtype=np.float32)
    result[:frames] = motion
    return result


def text_tokens(tokens, maximum=20):
    values = tokens.split() if isinstance(tokens, str) else list(tokens)
    if not values or any(len(token.split("/")) != 2 for token in values):
        raise ValueError("Bound HumanML word/POS tokens required")
    original_length = len(values)
    values = ["sos/OTHER"] + values[:maximum] + ["eos/OTHER"]
    length = len(values)
    return values + ["unk/OTHER"] * (maximum + 2 - length), length, original_length


def restore_embedding_order(embeddings, caption_order, motion_order):
    value = np.asarray(embeddings)
    caption_order, motion_order = map(np.asarray, (caption_order, motion_order))
    count = len(value)
    expected = np.arange(count)
    if (value.ndim != 2 or not np.array_equal(np.sort(caption_order), expected)
            or not np.array_equal(np.sort(motion_order), expected)):
        raise ValueError("Both orders must be complete permutations")
    return value[np.argsort(caption_order[motion_order])]


def retrieval_rows(text, motion):
    text, motion = (np.asarray(x, dtype=np.float64) for x in (text, motion))
    if text.shape != motion.shape or text.ndim != 2 or len(text) != 32:
        raise ValueError("One common population of 32 text/motion pairs required")
    if not np.isfinite(text).all() or not np.isfinite(motion).all():
        raise ValueError("Nonfinite embedding")
    # Direct differences independently verify the official dot-product formula.
    distances = np.linalg.norm(text[:, None] - motion[None], axis=-1)
    orders = np.argsort(distances, axis=1, kind="stable")
    ranks = np.argmax(orders == np.arange(32)[:, None], axis=1) + 1
    return distances.diagonal().copy(), ranks, distances


def all_pair_diversity(motion):
    value = np.asarray(motion, dtype=np.float64)
    if value.ndim != 2 or len(value) < 2 or not np.isfinite(value).all():
        raise ValueError("At least two finite embeddings required")
    first, second = np.triu_indices(len(value), k=1)
    return float(np.linalg.norm(value[first] - value[second], axis=-1).mean())
