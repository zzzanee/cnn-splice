"""Synthetic checks only; no historical inputs, model loading or inference."""
import numpy as np
import pytest

from replay import align, frame, masks, metrics, transitions


def arrays():
    return dict(position=np.array([161, 640, 641, 9840, 9841]),
                strand=np.array([False, True, False, True, False]),
                scores=np.array([[.1, .2], [.8, .9], [.9, .8], [.2, .1], [.5, .6]]),
                truth=np.array([[False, False], [True, False], [True, True], [False, True], [False, False]]),
                canonical=np.ones((5, 2), bool))


def test_complete_key_join_not_row_order():
    a = arrays()
    ref = frame(a, 'donor', 1, 10000)
    shuffled = {k: v[[4, 2, 0, 3, 1]] for k, v in a.items()}
    assert align(ref, frame(shuffled, 'donor', 1, 10000)).equals(ref)
    for kw in ({'assembly': 'other'}, {'chromosome': 'other'}):
        with pytest.raises(ValueError, match='Identity mismatch'):
            align(ref, frame(a, 'donor', 1, 10000, **kw))
    with pytest.raises(ValueError, match='Identity mismatch'):
        align(ref, frame(a, 'acceptor', 1, 10000))
    other_crop = ref.copy()
    other_crop.index = other_crop.index.set_levels([2], level='crop_start')
    with pytest.raises(ValueError, match='Identity mismatch'):
        align(ref, other_crop)


def test_mismatch_duplicates_missing_nonfinite_rejected():
    a = arrays()
    ref = frame(a, 'donor', 1, 10000)
    for column in ('truth', 'canonical', 'short', 'long'):
        other = ref.copy()
        other.iloc[0, other.columns.get_loc(column)] = not other.iloc[0][column]
        with pytest.raises(ValueError, match='mismatch'):
            align(ref, other)
    with pytest.raises(ValueError, match='Identity mismatch'):
        align(ref, ref.iloc[:-1])
    for score in (np.nan, np.inf, -np.inf, 1.1):
        other = arrays()
        other['scores'][0, 0] = score
        with pytest.raises(ValueError, match='scores'):
            frame(other, 'donor', 1, 10000)
    a['position'][1] = a['position'][0]
    a['strand'][1] = a['strand'][0]
    with pytest.raises(ValueError, match='Duplicate'):
        frame(a, 'donor', 1, 10000)


def test_unsupported_stratum_is_unavailable_not_zero():
    a = arrays()
    a['truth'][:] = False
    result = metrics(frame(a, 'donor', 1, 10000), {}, 0, 0, 5, 10000)
    assert result['tp'] == 0 and result['unmatched'] == 5
    for field in ('precision', 'recall', 'f1', 'ap', 'top_k_hit_rate', 'recall_all_annotated'):
        assert result[field] is None


def test_strand_crop_boundaries_and_short_only_not_long():
    p = np.array([160, 161, 640, 641, 9361, 9362, 9841, 9842, 10000, 10161])
    plus_short, plus_long = masks(p, np.zeros(len(p), bool), 1)
    assert plus_short.tolist() == [False, True, True, True, True, True, True, False, False, True]
    assert plus_long.tolist() == [False, False, False, True, True, False, False, False, False, False]
    minus_short, minus_long = masks(p, np.ones(len(p), bool), 1)
    assert minus_short.tolist() == [True, True, True, True, True, True, False, False, False, True]
    assert minus_long.tolist() == [False, False, True, True, False, False, False, False, False, False]
    # All four outcomes exist; short-only context is excluded, never substituted as long.
    calls_a = np.array([True, True, False, False, True])
    calls_b = np.array([True, False, True, False, True])
    eligible_long = np.array([True, True, True, True, False])
    result = transitions(calls_a, calls_b, eligible_long)
    assert result == dict(n=4, both=1, neither=1, short_only=1, long_only=1)
    assert result['both'] + result['short_only'] == int(calls_a[eligible_long].sum())
    assert result['both'] + result['long_only'] == int(calls_b[eligible_long].sum())
    assert transitions(calls_a, calls_b, np.zeros(5, bool))['n'] == 0
    with pytest.raises(ValueError, match='shape'):
        transitions(calls_a[:-1], calls_b, eligible_long)
