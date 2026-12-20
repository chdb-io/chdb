"""
filter(items/like/regex, axis=0) and add_prefix/add_suffix(axis=0) act on the
row labels, as in pandas.
"""

import pandas as pd
import pytest

from datastore import DataStore
from tests.test_utils import assert_datastore_equals_pandas

DATA = {"ax": [1, 2, 3], "b": [4, 5, 6]}
LABELS = ["apple", "banana", "avocado"]


def make_pair():
    pd_df = pd.DataFrame(DATA, index=LABELS)
    return DataStore(pd_df.copy()), pd_df


@pytest.mark.parametrize("axis", [0, "index", "rows"])
@pytest.mark.parametrize(
    "kwargs",
    [{"items": ["banana", "apple", "nope"]}, {"like": "a"}, {"regex": "^a"}, {"like": "zzz"}],
)
def test_filter_row_labels(kwargs, axis):
    ds, pd_df = make_pair()
    assert_datastore_equals_pandas(ds.filter(axis=axis, **kwargs), pd_df.filter(axis=axis, **kwargs))


@pytest.mark.parametrize("axis", [None, 1, "columns"])
def test_filter_column_labels(axis):
    ds, pd_df = make_pair()
    assert_datastore_equals_pandas(ds.filter(like="a", axis=axis), pd_df.filter(like="a", axis=axis))


@pytest.mark.parametrize("axis", [None, 0, "index", 1, "columns"])
@pytest.mark.parametrize("method", ["add_prefix", "add_suffix"])
def test_affix_axis(method, axis):
    ds, pd_df = make_pair()
    ds_result = getattr(ds, method)("p_", axis=axis)
    pd_result = getattr(pd_df, method)("p_", axis=axis)
    assert list(ds_result.columns) == list(pd_result.columns)
    assert_datastore_equals_pandas(ds_result, pd_result)


@pytest.mark.parametrize("method", ["add_prefix", "add_suffix"])
def test_affix_rows_then_column_mask(method):
    ds, pd_df = make_pair()
    ds_result = getattr(ds, method)("p_", axis=0)
    pd_result = getattr(pd_df, method)("p_", axis=0)
    assert_datastore_equals_pandas(ds_result[ds_result["ax"] > 1], pd_result[pd_result["ax"] > 1])


@pytest.mark.parametrize("method", ["add_prefix", "add_suffix"])
def test_affix_invalid_axis(method):
    ds, pd_df = make_pair()
    for frame in (pd_df, ds):
        with pytest.raises(ValueError, match="No axis named 2"):
            getattr(frame, method)("p_", axis=2)


def test_filter_row_labels_after_sort_and_before_mask():
    ds, pd_df = make_pair()
    ds_result = ds.sort_values("ax", ascending=False).filter(like="a", axis=0)
    pd_result = pd_df.sort_values("ax", ascending=False).filter(like="a", axis=0)
    assert_datastore_equals_pandas(ds_result[ds_result["b"] > 4], pd_result[pd_result["b"] > 4], check_index=True)
    assert len(ds_result) == len(pd_result)


def test_affix_row_labels_match_pandas():
    ds, pd_df = make_pair()
    assert_datastore_equals_pandas(ds.add_prefix("p_", axis=0), pd_df.add_prefix("p_", axis=0), check_index=True)
