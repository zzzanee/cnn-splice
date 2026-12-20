import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('f01_metrics', Path(__file__).with_name('metrics.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_ties_and_strand_identity():
    a = m.ranking([1, 0, 0, 1], [.5]*4, [2, 1, 1, 2], [0, 1, 0, 1])
    assert a['top_k_hits'] == 0 and a['ap'] == .5
    b = m.ranking([0, 1], [.5, .5], [1, 1], [1, 0])
    assert b['top_k_hit_rate'] == 1


def test_masks_empty_and_all_positive():
    a = m.ranking([1, 0], [.9, .8], [1, 2], [0, 0], np.array([False, True]))
    assert a['ap'] is None and a['top_k_hit_rate'] is None and a['eligible_positions'] == 1
    assert m.ranking([], [], [], [])['reference_sites'] == 0
    assert m.ranking([1, 1], [.1, .2], [1, 2], [0, 0])['ap'] == 1
    assert m.ranking([1, 0], [.9, .8], [1, 2], [0, 0], np.array([False, False]))['ap'] is None


def test_invalid_ids_scores_and_mask():
    with pytest.raises(ValueError, match='Duplicate'):
        m.ranking([1, 0], [.9, .8], [1, 1], [0, 0])
    with pytest.raises(ValueError, match='Nonfinite'):
        m.ranking([1], [np.nan], [1], [0])
    with pytest.raises(ValueError, match='mask'):
        m.ranking([1], [.9], [1], [0], np.array([1]))
