"""
Test str.pad/center/ljust/rjust/zfill on non-ASCII text (Mirror Code Pattern).

Padding must count characters (not UTF-8 bytes), never truncate longer
strings, and center() must split the padding the same way pandas does.
"""

import pandas as pd
import pytest
from datastore import DataStore

VALUES = ['ab', 'éé', 'ß', 'Straße', '😀x日本', '', 'a', 'abc']
WIDTHS = [-1, 0, 1, 2, 3, 4, 5, 6, 9]


@pytest.fixture
def frames():
    pd_df = pd.DataFrame({'col': VALUES})
    return pd_df, DataStore.from_df(pd_df)


@pytest.mark.parametrize('width', WIDTHS)
class TestStrPadUnicodeMirror:
    def test_pad(self, frames, width):
        pd_df, ds = frames
        pd.testing.assert_series_equal(ds['col'].str.pad(width).to_pandas(), pd_df['col'].str.pad(width))

    def test_pad_fillchar(self, frames, width):
        pd_df, ds = frames
        pd_result = pd_df['col'].str.pad(width, fillchar='é')
        pd.testing.assert_series_equal(ds['col'].str.pad(width, fillchar='é').to_pandas(), pd_result)

    def test_center(self, frames, width):
        pd_df, ds = frames
        pd.testing.assert_series_equal(ds['col'].str.center(width, '*').to_pandas(), pd_df['col'].str.center(width, '*'))

    def test_ljust(self, frames, width):
        pd_df, ds = frames
        pd.testing.assert_series_equal(ds['col'].str.ljust(width, '-').to_pandas(), pd_df['col'].str.ljust(width, '-'))

    def test_rjust(self, frames, width):
        pd_df, ds = frames
        pd.testing.assert_series_equal(ds['col'].str.rjust(width, '-').to_pandas(), pd_df['col'].str.rjust(width, '-'))

    def test_zfill(self, frames, width):
        pd_df, ds = frames
        pd.testing.assert_series_equal(ds['col'].str.zfill(width).to_pandas(), pd_df['col'].str.zfill(width))


class TestStrPadUnicodeChains:
    def test_center_with_missing_values(self):
        pd_df = pd.DataFrame({'col': ['é', None, 'ab']})
        ds = DataStore.from_df(pd_df)
        pd.testing.assert_series_equal(ds['col'].str.center(5, '*').to_pandas(), pd_df['col'].str.center(5, '*'))
