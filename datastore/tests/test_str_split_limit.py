"""str.split() honours the n limit like pandas."""

import pandas as pd
import pytest

from datastore import DataStore

CASES = [
    (["a-b-c-d", "e-f", "g", "-h-", ""], "-", 1),
    (["a-b-c-d", "e-f"], "-", 2),
    (["a--b--c", "d"], "--", 1),
    (["a.b.c", "d"], ".", 1),
    (["a b c d", "  e  f  g  ", "h\ti\nj", "k", ""], None, 1),
    (["a b c d", " e  f "], None, 2),
    (["a-b-c", "d"], "-", 0),
    (["a-b-c", "d"], "-", 10),
]


def _lists(values):
    return [list(v) for v in values]


@pytest.mark.parametrize("data,pat,n", CASES)
def test_split_limit_matches_pandas(data, pat, n):
    pd_df = pd.DataFrame({"t": data})
    ds = DataStore(pd_df.copy())

    assert _lists(ds["t"].str.split(pat, n=n)) == _lists(pd_df["t"].str.split(pat, n=n))


@pytest.mark.parametrize("pat", ["-", None])
@pytest.mark.parametrize("index", [0, -1])
def test_split_limit_then_element_access(pat, index):
    sep = pat or " "
    pd_df = pd.DataFrame({"t": [sep.join("abc"), sep.join("de")]})
    ds = DataStore(pd_df.copy())

    ds["part"] = ds["t"].str.split(pat, n=1).str[index]
    pd_df["part"] = pd_df["t"].str.split(pat, n=1).str[index]

    assert list(ds["part"]) == list(pd_df["part"])


def test_split_limit_keeps_missing_value():
    ds = DataStore(pd.DataFrame({"t": ["a-b-c", None]}))

    parts = list(ds["t"].str.split("-", n=1))

    assert list(parts[0]) == ["a", "b-c"]
    assert pd.isna(parts[1])
