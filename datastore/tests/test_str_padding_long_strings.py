"""str padding methods must never shorten a value (pandas parity)."""

import pandas as pd
import pytest

from datastore import DataStore
from tests.test_utils import assert_series_equal

DATA = {'text': ['abcdefg', 'abcd', 'ab', 'héllo', 'ñ', '']}


@pytest.mark.parametrize(
    'method, args',
    [
        ('zfill', (4,)),
        ('rjust', (4, '*')),
        ('ljust', (4, '*')),
        ('pad', (4,)),
        ('rjust', (-1,)),
        ('rjust', (3, 'é')),
    ],
)
def test_padding_matches_pandas(method, args):
    pd_df = pd.DataFrame(DATA)
    ds_df = DataStore(DATA)

    pd_df['out'] = getattr(pd_df['text'].str, method)(*args)
    ds_df['out'] = getattr(ds_df['text'].str, method)(*args)

    assert_series_equal(ds_df['out'], pd_df['out'])


def test_center_keeps_long_strings():
    # Only values at least as long as the width: fill placement of shorter ones
    # is a separate, already xfailed, difference.
    data = {'text': ['abcdefg', 'abcd', 'héllo']}
    pd_df = pd.DataFrame(data)
    ds_df = DataStore(data)

    pd_df['out'] = pd_df['text'].str.center(4, fillchar='*')
    ds_df['out'] = ds_df['text'].str.center(4, fillchar='*')

    assert_series_equal(ds_df['out'], pd_df['out'])
