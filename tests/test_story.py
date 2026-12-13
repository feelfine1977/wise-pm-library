"""Population accounting and ranking conventions of the evaluation notebook."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip('matplotlib')
import wise

spec = importlib.util.spec_from_file_location('wise_story', Path(__file__).parents[1] / 'notebooks' / 'wise_story.py')
ws = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ws)


def test_missing_spend_areas_keep_their_flow_and_scored_population():
    cases = pd.DataFrame({'spend': [None, None, 'Known', 'Known'], 'flow': ['DF1', 'DF2', 'DF1', 'DF2']})
    key = ws.slice_key(cases, ['spend', 'flow'])
    assert list(key[:2]) == ['(missing spend area) | DF1', '(missing spend area) | DF2']
    scores = np.array([1.0, .8, 0, 0])
    table = ws.priority(scores, key)
    assert table.n.sum() == len(cases)
    assert table.loc[key[0], 'PI'] == pytest.approx(.55)
    assert table.loc[key[1], 'PI'] == pytest.approx(.35)
    assert ws.priority([1, .8, 0, 0], [None, None, 'a', 'a']).loc['(missing)', 'n'] == 2
    with pytest.raises(ValueError, match='reserved'):
        ws.slice_key(pd.DataFrame({'spend': [None, '(missing spend area)']}), ['spend'])


def test_story_and_library_use_same_deviation_gap_and_tie_order():
    scores = np.array([.8, .8, .8, .8, 0, np.nan])
    keys = np.array(['z', 'a', 'a', 'z', 'low', 'unscored'])
    for gamma in [0, 20]:
        actual = ws.priority(scores, keys, gamma=gamma)
        expected = wise.prioritize(pd.DataFrame({'score': scores, 'key': keys}), 'key', gamma=gamma).table
        assert list(actual.index) == list(expected.index)
        np.testing.assert_allclose(actual.PI, expected.stable_PI, atol=1e-12)
        assert list(ws.leading(actual).index) == ['a', 'z']
    shuffled = ws.priority(scores[::-1], keys[::-1])
    pd.testing.assert_frame_equal(shuffled, ws.priority(scores, keys))


def test_reference_population_is_preserved_when_drilling_into_a_slice():
    scores = [1, 0, .8, .2]
    table = ws.priority(scores, ['a', 'b', 'c', 'd'], family=['I', 'I', 'C', 'C'], mask=[True, False, True, False])
    assert table.loc['a', 'PI'] == pytest.approx(.5)
    assert table.loc['c', 'PI'] == pytest.approx(.3)


def test_fixed_constraint_weights_do_not_rebalance_missing_layer_evidence():
    from types import SimpleNamespace
    a = SimpleNamespace(lay=np.array(['A', 'A', 'B']), layers=['A', 'B'],
        E=np.array([[1, 0, 1], [1, 1, 1], [0, 0, 0]], dtype=bool),
        NU=np.array([[1., 0., 0.], [1., 0., 0.], [0., 0., 0.]]))
    actual = ws.case_deviation(a, {'A': 1, 'B': 1})
    np.testing.assert_allclose(actual[:2], [1/3, 1/4])
    assert np.isnan(actual[2])
    parts = ws.layer_contributions(a, {'A': 1, 'B': 1})
    np.testing.assert_allclose(parts.sum(axis=1, min_count=1), actual, equal_nan=True)
    np.testing.assert_allclose(ws.case_deviation(a, {'A': 1})[:2], [1., .5])
    assert parts.iloc[2].isna().all()


def test_document_ranking_uses_one_reference_for_mixed_flow_groups():
    scores = [.9, .1, .2, .2]
    actual = ws.priority(scores, ['mixed', 'mixed', 'other', 'other'])
    # Global mean .35; the mixed document has mean .5 and n=2.
    assert actual.loc['mixed', 'PI'] == pytest.approx(.3)
    assert actual.loc['mixed', 'n'] == 2
